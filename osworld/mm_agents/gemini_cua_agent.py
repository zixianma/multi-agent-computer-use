"""Gemini Computer Use agent for OSWorld.

Drives Google's native computer-use model (gemini-2.5-computer-use-preview) and
translates its UI function calls into OSWorld pyautogui actions. Matches the agent
contract used by run_macu_aws_nonblocking.py:
  - reset(logger)
  - predict(instruction, obs) -> (info_dict, [action_dict])   # one action per turn
  - step(action_dict) -> (obs, reward, terminated, info, meta) # executes via env

The model expects a browser environment: after each action we return a
FunctionResponse carrying {"url": ...} plus the new screenshot (its required loop).
Coordinates from the model are normalized to 0-999 and are denormalized to pixels.
"""
import logging
import os
from typing import Any, Dict, List, Tuple

logger = logging.getLogger("macu")

GEMINI_CUA_MODEL = "gemini-2.5-computer-use-preview-10-2025"


class GeminiCUAgent:
    def __init__(self, env, model=GEMINI_CUA_MODEL, screen_width=1920, screen_height=1080,
                 action_space="pyautogui", sleep_after_execution=3.0, max_tokens=1500,
                 api_key=None, **_):
        from google import genai
        from google.genai import types
        self.types = types
        self.env = env
        self.model = model
        self.W, self.H = screen_width, screen_height
        self.action_space = action_space
        self.sleep_after_execution = sleep_after_execution
        self.client = genai.Client(api_key=api_key or os.environ.get("GOOGLE_API_KEY"))
        self.tools = [types.Tool(computer_use=types.ComputerUse(environment=types.Environment.ENVIRONMENT_BROWSER))]
        self.config = types.GenerateContentConfig(tools=self.tools, temperature=0.0, max_output_tokens=max_tokens)
        self.contents: List[Any] = []
        self.last_fn = None
        self.url = "about:blank"

    def reset(self, _logger=None):
        self.contents = []
        self.last_fn = None
        self.url = "about:blank"

    # ── one model turn ───────────────────────────────────────────────────────
    def predict(self, instruction: str, obs: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict]]:
        types = self.types
        png = obs.get("screenshot")
        if not self.contents:
            self.contents = [types.Content(role="user", parts=[
                types.Part(text=instruction),
                types.Part.from_bytes(data=png, mime_type="image/png")])]
        else:
            # the model's required loop: return the previous action's result as a
            # function response with the current url + the post-action screenshot.
            self.contents.append(types.Content(role="user", parts=[types.Part.from_function_response(
                name=self.last_fn or "action", response={"url": self.url},
                parts=[types.FunctionResponsePart(inline_data=types.FunctionResponseBlob(
                    mime_type="image/png", data=png))])]))

        for attempt in range(4):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=self.contents, config=self.config)
                break
            except Exception as e:  # noqa: BLE001
                logger.warning("Gemini CU retry %d: %s", attempt + 1, str(e)[:120])
                if attempt == 3:
                    return {"response": f"[gemini error] {str(e)[:100]}"}, []
                import time; time.sleep(2 * (attempt + 1))

        cand = resp.candidates[0]
        self.contents.append(cand.content)
        parts = cand.content.parts or []
        text = "".join(p.text for p in parts if getattr(p, "text", None)).strip()
        fcs = [p.function_call for p in parts if getattr(p, "function_call", None)]
        if not fcs:
            return {"response": text or "done"}, []  # no action -> finished

        fc = fcs[0]
        self.last_fn = fc.name
        args = dict(fc.args or {})
        if fc.name == "navigate" and args.get("url"):
            self.url = args["url"]
        code, desc = self._to_pyautogui(fc.name, args)
        resp_text = (text + " " if text else "") + desc
        if not code:  # no-op action (e.g. open_web_browser): keep the loop going
            return {"response": resp_text}, [{"action": "import time\ntime.sleep(0.5)", "fn": fc.name}]
        return {"response": resp_text}, [{"action": code, "fn": fc.name}]

    # ── execute one pyautogui action via the env ─────────────────────────────
    def step(self, action: Dict[str, Any]) -> Tuple[Any, float, bool, Dict, Dict]:
        from osworld.mm_agents.gpt54_agent import Action
        sa = Action(action["action"], self.action_space)
        obs, reward, terminated, info = self.env.step(sa.get_action(), self.sleep_after_execution)
        return obs, reward, terminated, info, {"action": action}

    # ── action translation: Gemini CU function call -> pyautogui code ────────
    def _px(self, x): return int(round(float(x) / 1000.0 * self.W))
    def _py(self, y): return int(round(float(y) / 1000.0 * self.H))

    def _to_pyautogui(self, name: str, a: Dict[str, Any]) -> Tuple[str, str]:
        P = "import pyautogui\n"
        if name == "click_at":
            return P + f"pyautogui.click({self._px(a['x'])}, {self._py(a['y'])})", f"click ({a.get('x')},{a.get('y')})"
        if name == "hover_at":
            return P + f"pyautogui.moveTo({self._px(a['x'])}, {self._py(a['y'])})", "hover"
        if name == "type_text_at":
            x, y, txt = self._px(a["x"]), self._py(a["y"]), a.get("text", "")
            code = P + f"pyautogui.click({x}, {y})\n"
            if a.get("clear_before_typing", True):
                code += "pyautogui.hotkey('ctrl','a')\npyautogui.press('delete')\n"
            code += f"pyautogui.typewrite({txt!r}, interval=0.02)\n"
            if a.get("press_enter"):
                code += "pyautogui.press('enter')\n"
            return code, f"type {txt[:30]!r}"
        if name == "key_combination":
            keys = [k.strip().lower() for k in str(a.get("keys", "")).replace("+", " ").split() if k.strip()]
            return P + f"pyautogui.hotkey({', '.join(repr(k) for k in keys)})", f"keys {a.get('keys')}"
        if name == "scroll_document":
            d = a.get("direction", "down")
            if d in ("left", "right"):
                return P + f"pyautogui.hscroll({-600 if d=='left' else 600})", f"scroll {d}"
            return P + f"pyautogui.scroll({-600 if d=='down' else 600})", f"scroll {d}"
        if name == "scroll_at":
            x, y, d = self._px(a["x"]), self._py(a["y"]), a.get("direction", "down")
            mag = int(a.get("magnitude", 600) or 600)
            return P + f"pyautogui.moveTo({x},{y})\npyautogui.scroll({-mag if d=='down' else mag})", f"scroll_at {d}"
        if name == "drag_and_drop":
            return (P + f"pyautogui.moveTo({self._px(a['x'])},{self._py(a['y'])})\n"
                    f"pyautogui.dragTo({self._px(a['destination_x'])},{self._py(a['destination_y'])}, duration=0.6)"), "drag"
        if name == "navigate":
            url = a.get("url", "")
            return (P + f"pyautogui.hotkey('ctrl','l')\npyautogui.typewrite({url!r}, interval=0.02)\n"
                    "pyautogui.press('enter')"), f"navigate {url[:40]}"
        if name == "go_back":
            return P + "pyautogui.hotkey('alt','left')", "back"
        if name == "go_forward":
            return P + "pyautogui.hotkey('alt','right')", "forward"
        if name == "search":
            return P + "pyautogui.hotkey('ctrl','l')", "focus address/search bar"
        if name in ("open_web_browser", "wait_5_seconds"):
            return "", name  # no-op / handled by the keep-alive sleep
        logger.warning("Gemini CU: unhandled action %s %s", name, a)
        return "", f"unhandled:{name}"
