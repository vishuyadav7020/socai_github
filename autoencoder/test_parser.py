# test_parser.py

from utils.parser import load_logs

logs = load_logs("data/logs.txt")

print(logs[:3])