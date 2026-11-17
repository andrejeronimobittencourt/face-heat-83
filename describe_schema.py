#!/usr/bin/env python3
"""Print the 83-point landmark schema, or export it as JSON."""

import argparse
from pathlib import Path

from faceheat83.schema import format_table, write_json


def parse_args():
  parser = argparse.ArgumentParser(description='Print or export the landmark schema.')
  parser.add_argument('--json', type=Path, help='Write the schema to this JSON file.')
  return parser.parse_args()


def main():
  args = parse_args()
  if args.json:
    print(f'Wrote {write_json(args.json)}')
  else:
    print(format_table())


if __name__ == '__main__':
  main()
