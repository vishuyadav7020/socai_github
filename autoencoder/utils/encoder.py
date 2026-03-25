def encode_log(log):
    return [
        log["status_code"] / 1000,

        # Method
        1 if log["method"] == "GET" else 0,
        1 if log["method"] == "POST" else 0,
        1 if log["method"] == "PUT" else 0,
        1 if log["method"] == "DELETE" else 0,

        # Endpoint signals
        1 if "admin" in log["endpoint"] else 0,
        1 if "login" in log["endpoint"] else 0,
        1 if "register" in log["endpoint"] else 0,

        # New behavioral features
        log["response_size"] / 10000,
        log["response_time"] / 5000,
    ]