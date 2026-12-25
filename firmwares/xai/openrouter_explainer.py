import os
import json
import requests


def explain_inspection(detections, xmccv_results):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return {"llm_status": "not_configured"}

    model = os.environ.get(
        "OPENROUTER_MODEL", "openai/gpt-4o-mini"
    )

    evidence = {
        "detections": detections or [],
        "xmccv_results": xmccv_results or {}
    }

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "X-Title": "PCBVISION XAI"
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Explain PCB inspection evidence using only "
                            "the supplied data. Do not invent defects or "
                            "locations. If evidence is insufficient, say so. "
                            "Never determine PASS/FAIL. Return only JSON "
                            "with string fields defect, location, "
                            "explanation, recommendation."
                        )
                    },
                    {
                        "role": "user",
                        "content": json.dumps(evidence, default=str)
                    }
                ],
                "temperature": 0.2,
                "max_tokens": 350
            },
            timeout=25
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        content = content.strip()

        if content.startswith("```"):
            content = content.split("\n", 1)[-1].strip()
            if content.endswith("```"):
                content = content[:-3].strip()
            if content.startswith("json"):
                content = content[4:].strip()

        data = json.loads(content)
        return {
            "llm_status": "success",
            "defect": str(data.get("defect", "")),
            "location": str(data.get("location", "")),
            "explanation": str(data.get("explanation", "")),
            "recommendation": str(data.get("recommendation", ""))
        }
    except requests.exceptions.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else None
        try:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
        except Exception:
            detail = "Unable to read HTTP error details"
        print(f"[XAI] OpenRouter HTTP error: status={status_code}, detail={detail}")
        return {"llm_status": "failed", "llm_error": f"http_{status_code}"}
    except Exception as exc:
        print(f"[XAI] OpenRouter error: {type(exc).__name__}: {exc}")
        return {"llm_status": "failed", "llm_error": type(exc).__name__}
