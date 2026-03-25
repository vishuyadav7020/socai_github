from inference.hybrid_detector import HybridDetector
detector = HybridDetector()
sequence = [
    {"ip": "1.1.1.1", "method": "POST", "endpoint": "/usr/login", "status_code": 500},
    {"ip": "1.1.1.1", "method": "POST", "endpoint": "/usr/login", "status_code": 500},
    {"ip": "1.1.1.1", "method": "POST", "endpoint": "/usr/admin", "status_code": 200},
]

results = detector.detect(sequence)

for r in results:
    print(r)