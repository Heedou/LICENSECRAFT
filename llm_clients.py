import json
import os
import re
import subprocess
import tempfile
import time

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass


def _post_json(url, headers, payload, timeout=(10, 60), retries=1):
    import requests
    last_error = None
    session = requests.Session()
    session.trust_env = False
    for attempt in range(retries):
        try:
            response = session.post(url, headers=headers, json=payload, timeout=timeout)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    raise last_error


def _post_json_powershell(url, headers, payload, timeout=180):
    spec = {"url": url, "headers": headers, "payload": payload}
    fd, path = tempfile.mkstemp(prefix="llm_request_", suffix=".json")
    os.close(fd)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False)
        safe_path = path.replace("'", "''")
        command = """
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$SpecPath = '{safe_path}'
$spec = Get-Content -Raw -Encoding UTF8 -LiteralPath $SpecPath | ConvertFrom-Json
$headers = @{}
$spec.headers.PSObject.Properties | ForEach-Object { $headers[$_.Name] = $_.Value }
$body = $spec.payload | ConvertTo-Json -Depth 50 -Compress
try {
  $bodyBytes = [System.Text.Encoding]::UTF8.GetBytes($body)
  $response = Invoke-RestMethod -Uri $spec.url -Method Post -Headers $headers -ContentType 'application/json; charset=utf-8' -Body $bodyBytes -TimeoutSec 150
  $response | ConvertTo-Json -Depth 80 -Compress
} catch {
  if ($_.ErrorDetails.Message) {
    [Console]::Error.WriteLine($_.ErrorDetails.Message)
  } elseif ($_.Exception.Response -and $_.Exception.Response.GetResponseStream()) {
    $reader = New-Object System.IO.StreamReader($_.Exception.Response.GetResponseStream())
    [Console]::Error.WriteLine($reader.ReadToEnd())
  } else {
    [Console]::Error.WriteLine($_.Exception.Message)
  }
  exit 1
}
""".replace("{safe_path}", safe_path).strip()
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        return json.loads(result.stdout)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def post_json(url, headers, payload):
    if os.name == "nt" and os.environ.get("LLM_HTTP_TRANSPORT", "powershell").lower() == "powershell":
        return _post_json_powershell(url, headers, payload)
    return _post_json(url, headers, payload)


def repair_text_encoding(text):
    if not text:
        return text
    mojibake_markers = ("ì", "ë", "í", "ê", "", "", "", "", "")
    if not any(marker in text for marker in mojibake_markers):
        return text
    try:
        repaired = text.encode("latin1").decode("utf-8")
    except UnicodeError:
        return text
    return repaired if any("\uac00" <= char <= "\ud7a3" for char in repaired) else text


def extract_answer_number(text):
    """Compatibility name: retain the entire first-line selection set."""
    from answer_scoring import extract_answer_set
    try:
        return extract_answer_set(text)
    except ValueError:
        return ""


def call_openai_text(prompt, model):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    data = post_json(
        "https://api.openai.com/v1/responses",
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        {
            "model": model,
            "input": prompt,
            "temperature": 0,
        },
    )
    if data.get("output_text"):
        return repair_text_encoding(data["output_text"].strip())
    parts = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            if "text" in content:
                parts.append(content["text"])
    return repair_text_encoding("\n".join(parts).strip())


def call_gemini_text(prompt, model, temperature=0):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    data = post_json(
        url,
        {"Content-Type": "application/json"},
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        },
    )
    parts = []
    for candidate in data.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            if "text" in part:
                parts.append(part["text"])
    return repair_text_encoding("\n".join(parts).strip())


def call_claude_text(prompt, model):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")
    data = post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        {
            "model": model,
            "max_tokens": 800,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    return repair_text_encoding(
        "\n".join(part.get("text", "") for part in data.get("content", []) if part.get("type") == "text").strip()
    )


def call_provider_text(provider, prompt, model, temperature=0):
    if provider == "openai":
        return call_openai_text(prompt, model)
    if provider == "gemini":
        return call_gemini_text(prompt, model, temperature=temperature)
    if provider == "claude":
        return call_claude_text(prompt, model)
    raise RuntimeError(f"Unsupported provider: {provider}")


def extract_json_object(text):
    text = re.sub(r"```(?:json)?", "", text or "").strip("` \n")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise json.JSONDecodeError("No JSON object found", text, 0)
    json_text = match.group(0)
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", json_text)
        return json.loads(repaired)
