import requests, json, sys

ports = [8080, 8081, 8082]
found = []

for port in ports:
    try:
        r = requests.get(f"http://localhost:{port}/health", timeout=3)
        if r.status_code == 200:
            status = "LIVE"
            found.append(port)
        else:
            status = f"HTTP {r.status_code}"
    except requests.ConnectionError:
        status = "DOWN"
    except Exception as e:
        status = f"ERR ({e.__class__.__name__})"
    print(f"  port {port}: {status}")

if found:
    port = found[0]
    print(f"\nServer is UP on port {port}")
    try:
        m = requests.get(f"http://localhost:{port}/v1/models", timeout=3)
        if m.status_code == 200:
            data = m.json()
            if data.get("data"):
                for model in data["data"]:
                    print(f"  model id : {model['id']}")
    except Exception:
        pass
    try:
        s = requests.get(f"http://localhost:{port}/slots", timeout=3)
        if s.status_code == 200:
            slots = s.json()
            for sl in slots:
                state = sl.get("state", "?")
                ctx   = sl.get("n_ctx", "?")
                print(f"  slot     : state={state}  ctx={ctx}")
    except Exception:
        pass
else:
    print("\nNo server found. Start a model bat file first.")
