"""Claude computer-use executor for the OSWorld CUA harness.

Wraps Anthropic's native computer-use tool (computer_20250124) behind the same
interface as Qwen35VLAgent / GPT54Agent:

    predict(instruction: str, obs: Dict) -> (response_text, [pyautogui_code, ...])

Actions are returned as pyautogui code strings, or the special tokens
"DONE" / "FAIL" / "WAIT" understood by the harness loop.

Design notes:
- Screenshots are downscaled to 1280x720 for the model (Anthropic's recommended
  resolution band); returned coordinates are scaled back to the real 1920x1080.
- Conversation history is kept across predict() calls; only the newest
  KEEP_IMAGES screenshots stay inline (older ones are replaced with a text
  placeholder) to bound token cost.
- A model turn with no tool_use block is treated as completion (DONE), or FAIL
  if the text declares the task infeasible.
"""
from __future__ import annotations

import base64
import io
import logging
import os
from typing import Dict, List, Tuple

import anthropic
from PIL import Image

logger = logging.getLogger("desktopenv.claude_cua_agent")

MODEL_W, MODEL_H = 1280, 720
KEEP_IMAGES = 3

# Opus 4.8 has no native computer_* tool type, so we describe the same action
# vocabulary as a custom tool. Coordinates are in the 1280x720 screenshot space
# (the agent scales them back to the real display).
COMPUTER_TOOL = {
    "name": "computer",
    "description": (
        f"Control an Ubuntu desktop shown in the {MODEL_W}x{MODEL_H} screenshot. "
        "All coordinates are [x, y] pixels in that screenshot. After each action "
        "you receive a fresh screenshot. Use 'screenshot' to just look again, "
        "'wait' to let the UI settle."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["left_click", "right_click", "middle_click", "double_click",
                          "triple_click", "mouse_move", "left_click_drag", "type",
                          "key", "scroll", "hold_key", "wait", "screenshot"],
            },
            "coordinate": {"type": "array", "items": {"type": "integer"},
                            "description": "[x, y] target for click/move/scroll; end point for drag"},
            "start_coordinate": {"type": "array", "items": {"type": "integer"},
                                  "description": "[x, y] start point for left_click_drag"},
            "text": {"type": "string",
                      "description": "Text to type, or key combo for 'key'/'hold_key' (e.g. 'ctrl+s', 'enter')"},
            "scroll_direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
            "scroll_amount": {"type": "integer", "description": "Scroll clicks, default 3"},
            "duration": {"type": "number", "description": "Seconds for hold_key/wait"},
        },
        "required": ["action"],
    },
}


def _to_model_png(screenshot_bytes: bytes) -> Tuple[str, float, float]:
    """Downscale to model resolution; return (b64_png, sx, sy) scale factors."""
    img = Image.open(io.BytesIO(screenshot_bytes))
    real_w, real_h = img.size
    sx, sy = real_w / MODEL_W, real_h / MODEL_H
    img = img.convert("RGB").resize((MODEL_W, MODEL_H), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), sx, sy


class ClaudeCUAAgent:
    def __init__(
        self,
        model: str = "claude-opus-4-8",
        max_tokens: int = 4096,
        history_n: int = 100,  # accepted for interface parity; images capped separately
        **_ignored,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            timeout=float(os.environ.get("OSWORLD_OPENAI_TIMEOUT", "180")),
        )
        self.messages: List[dict] = []
        self._pending_tool_use_id = None
        self._sx = self._sy = 1.0

    def reset(self, *_a, **_k):
        self.messages = []
        self._pending_tool_use_id = None

    # -- action conversion ---------------------------------------------------
    def _xy(self, coord) -> Tuple[int, int]:
        return int(round(coord[0] * self._sx)), int(round(coord[1] * self._sy))

    def _action_to_pyautogui(self, inp: dict) -> str:
        act = inp.get("action")
        if act in ("screenshot", "cursor_position", "wait"):
            return "WAIT"
        if act in ("left_click", "right_click", "middle_click", "double_click", "triple_click"):
            x, y = self._xy(inp.get("coordinate", [MODEL_W // 2, MODEL_H // 2]))
            fn = {"left_click": f"pyautogui.click({x}, {y})",
                  "right_click": f"pyautogui.rightClick({x}, {y})",
                  "middle_click": f"pyautogui.middleClick({x}, {y})",
                  "double_click": f"pyautogui.doubleClick({x}, {y})",
                  "triple_click": f"pyautogui.tripleClick({x}, {y})"}[act]
            return fn
        if act == "mouse_move":
            x, y = self._xy(inp.get("coordinate", [0, 0]))
            return f"pyautogui.moveTo({x}, {y})"
        if act == "left_click_drag":
            sxy = inp.get("start_coordinate") or inp.get("coordinate") or [0, 0]
            x0, y0 = self._xy(sxy)
            x1, y1 = self._xy(inp.get("coordinate", sxy))
            return (f"pyautogui.moveTo({x0}, {y0})\n"
                    f"pyautogui.dragTo({x1}, {y1}, duration=0.8, button='left')")
        if act == "type":
            text = inp.get("text", "")
            b64 = base64.b64encode(text.encode()).decode()
            return ("import base64, pyautogui\n"
                    f"pyautogui.typewrite(base64.b64decode('{b64}').decode(), interval=0.03)")
        if act == "key":
            keys = inp.get("text", "").replace("super", "win").split("+")
            keys = [k.strip().lower() for k in keys if k.strip()]
            if len(keys) == 1:
                return f"pyautogui.press({keys[0]!r})"
            return f"pyautogui.hotkey({', '.join(repr(k) for k in keys)})"
        if act == "scroll":
            x, y = self._xy(inp.get("coordinate", [MODEL_W // 2, MODEL_H // 2]))
            amount = int(inp.get("scroll_amount", 3))
            direction = inp.get("scroll_direction", "down")
            clicks = -amount if direction == "down" else amount
            if direction in ("left", "right"):
                h = -amount if direction == "left" else amount
                return f"pyautogui.moveTo({x}, {y})\npyautogui.hscroll({h})"
            return f"pyautogui.moveTo({x}, {y})\npyautogui.scroll({clicks})"
        if act == "hold_key":
            key = inp.get("text", "shift").lower()
            dur = float(inp.get("duration", 1.0))
            return (f"import pyautogui, time\npyautogui.keyDown({key!r})\n"
                    f"time.sleep({dur})\npyautogui.keyUp({key!r})")
        if act in ("left_mouse_down", "left_mouse_up"):
            fn = "mouseDown" if act == "left_mouse_down" else "mouseUp"
            return f"pyautogui.{fn}(button='left')"
        logger.warning("Unmapped computer action: %s", act)
        return "WAIT"

    def _prune_images(self):
        """Keep only the newest KEEP_IMAGES screenshots inline."""
        seen = 0
        for msg in reversed(self.messages):
            if msg["role"] != "user":
                continue
            for block in msg["content"] if isinstance(msg["content"], list) else []:
                if block.get("type") == "tool_result":
                    content = block.get("content") or []
                    has_img = any(c.get("type") == "image" for c in content if isinstance(c, dict))
                    if has_img:
                        seen += 1
                        if seen > KEEP_IMAGES:
                            block["content"] = [{"type": "text", "text": "[earlier screenshot omitted]"}]
                elif block.get("type") == "image":
                    seen += 1
                    if seen > KEEP_IMAGES:
                        idx = msg["content"].index(block)
                        msg["content"][idx] = {"type": "text", "text": "[earlier screenshot omitted]"}

    # -- main ---------------------------------------------------------------
    def predict(self, instruction: str, obs: Dict) -> Tuple[str, List[str]]:
        b64, self._sx, self._sy = _to_model_png(obs["screenshot"])
        img_block = {"type": "image",
                     "source": {"type": "base64", "media_type": "image/png", "data": b64}}
        if not self.messages:
            self.messages.append({"role": "user", "content": [
                {"type": "text", "text":
                    "You are operating an Ubuntu desktop through the computer tool to "
                    "complete this task:\n\n" + instruction + "\n\n"
                    "Work step by step. When the task is fully complete, reply with a "
                    "final text message (no tool call) summarizing what you did. If the "
                    "task is impossible, reply with a text message starting with FAIL."},
                img_block,
            ]})
        elif self._pending_tool_use_id:
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": self._pending_tool_use_id,
                 "content": [img_block]},
            ]})
            self._pending_tool_use_id = None
        else:
            self.messages.append({"role": "user", "content": [
                {"type": "text", "text": "Current screen:"}, img_block]})
        self._prune_images()

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            tools=[COMPUTER_TOOL],
            messages=self.messages,
        )
        # record assistant turn verbatim
        content_dump = []
        text_parts = []
        tool_use = None
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
                content_dump.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                tool_use = block
                content_dump.append({"type": "tool_use", "id": block.id,
                                     "name": block.name, "input": block.input})
        self.messages.append({"role": "assistant", "content": content_dump})
        response_text = "\n".join(text_parts)

        if tool_use is None:
            token = "FAIL" if response_text.strip().upper().startswith("FAIL") else "DONE"
            logger.info("Claude CUA final response -> %s: %s", token, response_text[:200])
            return response_text, [token]

        self._pending_tool_use_id = tool_use.id
        code = self._action_to_pyautogui(tool_use.input)
        logger.info("Claude CUA action: %s -> %s", tool_use.input, code.replace("\n", "; ")[:160])
        return response_text, [code]
