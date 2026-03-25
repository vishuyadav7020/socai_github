import re

log_pattern = re.compile(
    r'(\d+\.\d+\.\d+\.\d+)\s-\s-\s\[.*?\]\s"(\w+)\s(.*?)\sHTTP.*?"\s(\d{3})\s(\d+).*?"(.*?)"\s(\d+)'
)

def parse_log_line(line):
    match = log_pattern.search(line)
    if match:
        ip, method, endpoint, status_code, size, referrer, response_time = match.groups()

        return {
            "ip": ip,
            "method": method,
            "endpoint": endpoint,
            "status_code": int(status_code),
            "response_size": int(size),
            "response_time": int(response_time),
        }
    return None


def load_logs(file_path):
    logs = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_log_line(line)
            if parsed:
                logs.append(parsed)

    print(f"✅ Loaded {len(logs)} logs")
    return logs