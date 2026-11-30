#!/usr/bin/env python3
# CLI scaffolding to run dsp.py's generate_features locally
#
# Usage examples:
#   python3 run.py --features features.txt --frequency 62.5 --axes accX accY accZ --scale-axes 1
#   python3 run.py --features "0.1, 0.2, 0.3, ..." --frequency 62.5 --axes accX accY accZ --scale-axes 1

import sys
import os
import re
import json
import argparse
import inspect
from importlib import metadata

import numpy as np

try:
    from dsp import generate_features
except ImportError as e:
    raise ImportError(
        'dsp.py must define a "generate_features" function, but it could not be imported: ' + str(e)
    ) from e

PARAMETERS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parameters.json')
REQUIREMENTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'requirements.txt')
REQUIRED_PYTHON_VERSION = (3, 12)

YELLOW = '\033[33m'
RESET = '\033[0m'


def print_warning(message):
    print(YELLOW + 'Warning: ' + message + RESET, file=sys.stderr)


def check_environment():
    if sys.version_info[:2] != REQUIRED_PYTHON_VERSION:
        print_warning(
            'expected Python {}.{}, but running Python {}.{}.{}'.format(
                REQUIRED_PYTHON_VERSION[0], REQUIRED_PYTHON_VERSION[1], *sys.version_info[:3]
            )
        )

    if not os.path.isfile(REQUIREMENTS_FILE):
        return

    with open(REQUIREMENTS_FILE, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            match = re.match(r'^([A-Za-z0-9_.-]+)==(.+)$', line)
            if not match:
                continue

            package, expected_version = match.group(1), match.group(2)
            try:
                installed_version = metadata.version(package)
            except metadata.PackageNotFoundError:
                print_warning('package "{}" from requirements.txt is not installed'.format(package))
                continue

            if installed_version != expected_version:
                print_warning(
                    'package "{}" version mismatch (requirements.txt wants {}, installed {})'.format(
                        package, expected_version, installed_version
                    )
                )


def param_to_arg_name(param):
    # e.g. "scale-axes" -> "scale_axes"
    return param.replace('-', '_')


def load_parameters():
    with open(PARAMETERS_FILE, 'r') as f:
        parameters = json.loads(f.read())

    items = []
    for group in parameters.get('parameters', []):
        for item in group.get('items', []):
            items.append(item)

    return parameters, items


def validate_parameters_against_function(fn, items):
    sig = inspect.signature(fn)
    fn_params = set(sig.parameters.keys())

    missing = []
    for item in items:
        arg_name = param_to_arg_name(item['param'])
        if arg_name not in fn_params:
            missing.append(item['param'])

    if missing:
        raise ValueError(
            'The following parameters.json params do not map to arguments in generate_features(): '
            + ', '.join(missing)
        )


def cast_param_value(item, raw_value):
    param_type = item.get('type')
    if param_type == 'int':
        return int(raw_value)
    if param_type == 'float':
        return float(raw_value)
    if param_type in ('boolean', 'bool'):
        if isinstance(raw_value, bool):
            return raw_value
        return str(raw_value).lower() in ('1', 'true', 'yes')
    return raw_value


def format_result(result):
    # Keep the JSON human-readable, but collapse the (often large) features and labels arrays to one line.
    single_line_keys = [key for key in ('features', 'labels') if key in result]
    placeholders = {key: '__{}_PLACEHOLDER__'.format(key.upper()) for key in single_line_keys}

    result_with_placeholders = dict(result)
    for key, placeholder in placeholders.items():
        result_with_placeholders[key] = placeholder

    pretty = json.dumps(result_with_placeholders, indent=2)
    for key, placeholder in placeholders.items():
        pretty = pretty.replace('"' + placeholder + '"', json.dumps(result[key]))
    return pretty


def parse_features(raw):
    # Accept either a path to a file (comma-separated or JSON array), or an inline string of the same.
    if os.path.isfile(raw):
        with open(raw, 'r') as f:
            content = f.read()
    else:
        content = raw

    content = content.strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        data = [float(x) for x in content.split(',') if x.strip() != '']

    return np.array(data, dtype=float)


def parse_json_arg(raw):
    # Accept either a path to a JSON file, or an inline JSON value.
    if os.path.isfile(raw):
        with open(raw, 'r') as f:
            raw = f.read()
    return json.loads(raw)


def parse_named_axes(raw, axis_names, axes):
    example = json.dumps({name: axes[0] if axes else '<axis>' for name in axis_names})
    expected = 'Expected a JSON object (inline or a file path) mapping each of {} to one of the axes in --axes {}, e.g. \'{}\''.format(
        axis_names, axes, example)

    try:
        named_axes = parse_json_arg(raw)
    except json.JSONDecodeError as e:
        raise ValueError('--named-axes is not valid JSON ({}). {}'.format(e, expected)) from e

    if not isinstance(named_axes, dict):
        raise ValueError('--named-axes must be a JSON object. ' + expected)

    unknown = sorted(set(named_axes) - set(axis_names))
    missing = [name for name in axis_names if name not in named_axes]
    if unknown or missing:
        raise ValueError('--named-axes has the wrong keys (unknown: {}, missing: {}). {}'.format(
            unknown, missing, expected))

    invalid = {name: axis for name, axis in named_axes.items() if axis not in axes}
    if invalid:
        raise ValueError('--named-axes maps to axes that are not in --axes: {}. {}'.format(invalid, expected))

    return named_axes


def build_arg_parser(items, uses_state, axis_names):
    parser = argparse.ArgumentParser(description='Run dsp.py generate_features() from the CLI')
    parser.add_argument('--features', required=True,
                         help='Path to a JSON file with a features array, or an inline JSON array')
    parser.add_argument('--frequency', required=True, type=float, help='Sampling frequency')
    parser.add_argument('--axes', required=True, help='Comma-separated axis names, e.g. --axes accX,accY,accZ')

    parser.add_argument('--skip-graphs', action='store_true',
                         help='Do not generate graphs (passes draw_graphs=False), which keeps the output readable')

    if axis_names:
        parser.add_argument('--named-axes', required=True,
                             help='Path to a JSON file, or inline JSON, mapping named axes to data axes, '
                                  'e.g. \'{}\''.format(json.dumps({name: 'acc' + name for name in axis_names})))

    if uses_state:
        parser.add_argument('--state', default=None,
                             help='Path to a JSON file with existing state, or inline JSON (default: no state)')

    for item in items:
        parser.add_argument('--' + item['param'], required=True, help=item.get('help', ''))

    return parser


def main():
    check_environment()
    print(file=sys.stderr)

    parameters, items = load_parameters()

    validate_parameters_against_function(generate_features, items)

    uses_state = bool(parameters.get('info', {}).get('usesState'))
    axis_names = [axis['name'] for axis in parameters.get('info', {}).get('axes', [])]
    parser = build_arg_parser(items, uses_state, axis_names)
    args = parser.parse_args()

    raw_data = parse_features(args.features)
    axes = args.axes.split(',')

    call_args = {
        'implementation_version': parameters['version'],
        'draw_graphs': not args.skip_graphs,
        'raw_data': raw_data,
        'axes': axes,
        'sampling_freq': args.frequency,
    }

    if axis_names:
        try:
            call_args['named_axes'] = parse_named_axes(args.named_axes, axis_names, axes)
        except ValueError as e:
            parser.error(str(e))

    if uses_state:
        call_args['state'] = parse_json_arg(args.state) if args.state is not None else None

    for item in items:
        arg_name = param_to_arg_name(item['param'])
        raw_value = getattr(args, arg_name)
        call_args[arg_name] = cast_param_value(item, raw_value)

    result = generate_features(**call_args)

    if 'state' in call_args:
        # usesState: the result must contain 'state' (any object, not necessarily JSON-serializable)
        if 'state' not in result:
            raise ValueError('parameters.json has usesState set, so generate_features() must return a "state" key')
        try:
            json.dumps(result['state'])
        except (TypeError, ValueError) as e:
            raise ValueError('"state" returned by generate_features() must be JSON serializable: ' + str(e)) from e

    if isinstance(result.get('features'), np.ndarray):
        result['features'] = result['features'].tolist()

    print(format_result(result))


if __name__ == '__main__':
    main()
