"""Monthly Telegram backup reminders with persistent acknowledgements."""

from datetime import datetime, time
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zoneinfo import ZoneInfo

from trade.notification.telegram_notify import TelegramNotify

ZONE = ZoneInfo("Asia/Shanghai")
NOON = time(12)


class BackupReminder:
    def __init__(self, credentials, directory, logger):
        self.credentials = credentials
        self.directory = Path(directory)
        self.state_path = self.directory / "backup_reminder.json"
        self.logger = logger
        self.offset = 0

    def _save(self, state):
        with NamedTemporaryFile(mode="w", dir=self.directory, encoding="utf-8", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(state, handle, indent=2)
                handle.write("\n")
                handle.close()
                temporary.replace(self.state_path)
            finally:
                temporary.unlink(missing_ok=True)

    def _send_due(self, bot, state, now):
        if now.time() < NOON:
            return
        month = now.strftime("%Y-%m")
        day = now.date().isoformat()
        task = state.get(month)
        if task is None:
            task = state[month] = {"token": f"backup:{uuid4().hex}"}
            self._save(state)
        if task.get("completed_at") or task.get("last_sent_day") == day:
            return
        message = bot.call(
            "sendMessage",
            chat_id=bot.chat_id,
            text=f"Backup reminder for {month}\n\nBack up this live runner directory:\n{self.directory}",
            reply_markup={"inline_keyboard": [[
                {"text": "✅ Completed", "callback_data": task["token"]},
            ]]},
        )
        task.update(last_sent_day=day, chat_id=message["chat"]["id"])
        self._save(state)

    def _confirm(self, bot, state, callback, now):
        data = callback.get("data") or ""
        if not data.startswith("backup:"):
            return
        task = state.get(now.strftime("%Y-%m"), {})
        message = callback.get("message") or {}
        chat = message.get("chat", {})
        sender = callback.get("from", {}).get("id")
        # The destination restricts group acknowledgements to users in that chat.
        if task.get("token") != data or task.get("chat_id") != chat.get("id") or sender is None:
            try:
                bot.call("answerCallbackQuery", callback_query_id=callback["id"], text="This reminder has expired.")
            except RuntimeError as exc:
                self.logger.warning("Backup expiry display failed | %s", exc)
            return
        if chat.get("type") == "private" and sender != chat.get("id"):
            return
        if not task.get("completed_at"):
            completed = {**task, "completed_at": now.isoformat(), "completed_by": sender}
            month = now.strftime("%Y-%m")
            self._save({**state, month: completed})
            state[month] = completed
        try:
            bot.call("answerCallbackQuery", callback_query_id=callback["id"], text="Backup confirmed.")
        except RuntimeError:
            # The callback can expire before the next idle cycle. Still update the message.
            self.logger.info("Backup confirmation callback expired")
        try:
            bot.call(
                "editMessageText", chat_id=chat["id"], message_id=message["message_id"],
                text=f"✅ {now:%Y-%m} Backup complete\n\n{self.directory}",
                reply_markup={"inline_keyboard": []},
            )
        except RuntimeError as exc:
            self.logger.warning("Backup confirmation display failed | %s", exc)

    def run(self):
        """Process queued acknowledgements before deciding whether another reminder is due."""
        now = datetime.now(ZONE)
        state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {}
        task = state.get(now.strftime("%Y-%m"))
        if (not task and now.time() < NOON) or (task and task.get("completed_at")):
            return
        bot = TelegramNotify(self.credentials, logger=self.logger, timeout=5)
        updates = bot.call("getUpdates", offset=self.offset, timeout=0, allowed_updates=["callback_query"])
        for update in updates:
            if "callback_query" in update:
                self._confirm(bot, state, update["callback_query"], now)
            self.offset = update["update_id"] + 1
        self._send_due(bot, state, now)
