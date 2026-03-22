"""
AgentBus — task queue and result store for inter-agent coordination.
Agents don't call each other. They post tasks here and await results.
"""

import asyncio
import uuid
from datetime import datetime
from typing import Any


class AgentBus:
    def __init__(self):
        self.queue: asyncio.Queue = asyncio.Queue()
        self.results: dict[str, dict] = {}

    async def post_task(self, agent: str, payload: dict, task_id: str = None) -> str:
        task_id = task_id or str(uuid.uuid4())
        await self.queue.put({
            "task_id": task_id,
            "agent": agent,
            "payload": payload,
            "status": "pending",
            "posted_at": datetime.now().isoformat(),
        })
        return task_id

    async def post_result(self, task_id: str, result: Any) -> None:
        self.results[task_id] = {
            "result": result,
            "timestamp": datetime.now().isoformat(),
            "status": "complete",
        }

    async def get_result(self, task_id: str, timeout: int = 60) -> dict:
        start = datetime.now()
        while (datetime.now() - start).seconds < timeout:
            if task_id in self.results:
                return self.results.pop(task_id)
            await asyncio.sleep(0.3)
        return {"error": "timeout", "task_id": task_id}

    async def next_task(self) -> dict:
        return await self.queue.get()

    def task_done(self) -> None:
        self.queue.task_done()


# Singleton — import this everywhere
bus = AgentBus()
