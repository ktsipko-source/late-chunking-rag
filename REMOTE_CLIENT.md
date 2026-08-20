# Use the RAG proxy from a remote client

The RAG stack runs on one machine (the **host**). Other machines on the
same trusted network can use it as clients. A client runs only a chat
UI. Nothing heavy runs on the client.

```
Client machine: chat UI (dsh web / VSCode Copilot / any OpenAI client)
        |  LAN
        v
Host machine <HOST_IP>: rag_proxy (:8090) -> llama-server (:8080)
```

The proxy is the single entry point. It retrieves document excerpts,
injects them into the conversation, and forwards to the model. Clients
never talk to llama-server directly — only port 8090 is exposed.

## Security first

The proxy has **no authentication**. The network boundary is the only
protection. Follow these rules:

- Use it on a trusted private network only.
- Open port 8090 for that network only (see Part A).
- Never port-forward 8090 to the internet.

---

## Part A — one-time steps on the host

1. Open port 8090 for the local network.

   Windows (PowerShell as Administrator):

   ```powershell
   New-NetFirewallRule -DisplayName "RAG proxy 8090 (LAN)" -Direction Inbound -Protocol TCP -LocalPort 8090 -Action Allow -Profile Private
   ```

   Ubuntu (adjust the subnet to your network):

   ```bash
   sudo ufw allow from 192.168.0.0/16 to any port 8090 proto tcp
   ```

2. Keep the stack running: llama-server first, then the proxy
   (`run_rag_proxy.bat` / `./run_rag_proxy.sh`). The proxy already
   listens on `0.0.0.0`, so no code change is needed.

3. Find the host's IP address (`ipconfig` on Windows, `ip addr` on
   Linux) and give it to the client user. The steps below call it
   `<HOST_IP>`.

---

## Part B — check the connection (any client)

On the client machine, run:

```bash
curl -s http://<HOST_IP>:8090/v1/models | head -c 200
```

You must see JSON that names a model. No token is needed. If the
command hangs: the firewall rule is missing, the proxy is not running,
or the IP changed.

---

## Part C — client option 1: dsh web UI

Steps for Ubuntu 22.04. Other systems differ only in the Node.js
install.

### 1. Install Node.js 22 (Ubuntu 22.04 ships an old Node — too old for dsh)

```bash
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt-get install -y nodejs
node -v   # must print v22.x
```

### 2. Create the dsh provider config

```bash
mkdir -p ~/.dsh
cat > ~/.dsh/settings.yaml << 'EOF'
# dsh -> remote Late Chunking RAG proxy.
# The proxy injects document context and forwards to llama-server.
# The proxy has NO auth; RAG_PROXY_KEY is a dummy value that dsh
# requires for every OpenAI-compatible provider.
llm-pi-ai:
  providers:
    late-chunking-rag:
      name: Late Chunking RAG (remote)
      apiKeyEnv: RAG_PROXY_KEY
      api: openai-completions
      baseURL: http://<HOST_IP>:8090/v1
      models:
        - id: late-chunking-rag
EOF
```

Replace `<HOST_IP>` with the real address.

### 3. Start dsh

```bash
echo 'RAG_PROXY_KEY=local' > ~/.dsh/.env   # dummy value; dsh reads this file at launch
npx --yes @deepseek-ai/dsh web
```

The first start downloads ~210 MB (one time). Wait for the line
`dsh web: http://127.0.0.1:3080`, then open that URL in a browser
**on the client machine**.

### 4. Test

Select the model **Late Chunking RAG (remote)** and ask a question
that your documents answer. A correct answer cites the source as
`(DocName, p. N)`. Citations in this style prove that the document
database was used.

---

## Part D — client option 2: VSCode Copilot chat

Point the Copilot llm-gateway at the proxy in the client's VSCode
`settings.json`:

```json
"github.copilot.llm-gateway.serverUrl": "http://<HOST_IP>:8090/v1"
```

Restart VSCode. Ask a document question in the Copilot chat box; the
answer must carry `(DocName, p. N)` citations.

To revert, remove the setting (or point it back at your usual
gateway).

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| curl in Part B hangs | Firewall rule missing (Part A), or proxy not running |
| dsh refuses to start the provider | `RAG_PROXY_KEY` not set — create `~/.dsh/.env` (Part C step 3); any value works |
| Chat returns 502 | llama-server is not running on the host |
| Answers come without citations | Normal for questions unrelated to the documents — the relevance gate skips injection |
| Very slow answers | The model serves one request at a time — another user may be mid-question |
| Worked yesterday, dead today | The host's LAN IP changed (DHCP). Get the new IP, update the client config, restart the client |

## Notes

- Every remote question is processed on the host: retrieval,
  reranking, and generation share one GPU. Two heavy users will feel
  each other's latency.
- The proxy trims history to the real context window automatically;
  long conversations keep working.
- A remote dsh is a vanilla install: plugins on the host are not
  present on the client unless installed there too.
