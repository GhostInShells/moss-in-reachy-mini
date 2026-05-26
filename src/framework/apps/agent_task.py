import asyncio
import json
import os
import traceback
from datetime import datetime
from typing import Optional, List, Literal, Dict

from anthropic.types.beta import BetaThinkingConfigEnabledParam
from ghoshell_common.contracts import LoggerItf
from ghoshell_common.helpers import uuid
from ghoshell_container import IoCContainer, Provider, INSTANCE
from ghoshell_moss import new_channel, Message, Text
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.concepts.command import CommandTaskResult
from ghoshell_moss.core.blueprint.session import Session
from ghoshell_moss.contracts.workspace import Workspace
from pydantic import BaseModel, Field, PrivateAttr
from pydantic_ai import Tool, RunContext
from pydantic_ai.models.anthropic import AnthropicModelSettings
from pydantic_ai_backends import LocalBackend
from pydantic_deep import create_default_deps, create_deep_agent

from framework.apps.volc_websearch import VolcWebsearchService, websearch_chan


class TaskOutput(BaseModel):
    filenames: List[str] = Field(default_factory=list, description="The filename of the output file")
    summary: str = Field(default="", description="The summary of the task")
    tips: List[str] = Field(default_factory=list, description="The tips of the task")


class TaskOutputWithFileContents(TaskOutput):
    file_contents: Dict[str, str] = Field(description="The file contents of the files output")


class Task(BaseModel):
    id: str = Field(default_factory=uuid, description="The unique id of the task")
    name: str = Field(description="The name of the task")
    prompt: str = Field(description="The prompt of the task")
    status: Literal["doing", "done", "cancelled", "error"] = Field(description="The status of the task")

    _running: asyncio.Task = PrivateAttr()
    output: TaskOutput = Field(default_factory=TaskOutput, description="The output of the task")
    error: str = Field(default="", description="The error output of the task")


class AgentTaskService:
    def __init__(
        self,
        ws: Workspace,
        session: Session,
        logger: LoggerItf,
        websearch_service: VolcWebsearchService,
        instructions: str,
        agent_id: str,
    ) -> None:
        self._ws = ws
        self._session = session
        self._logger = logger
        self._websearch_service = websearch_service
        self._instructions = instructions
        self._agent_id = agent_id
        self._task_done_callback = None

        self._storage = None
        self._agent = None
        self._deps = None

        self._init_agent()

    def _init_agent(self) -> None:
        self._storage = self._ws.runtime().sub_storage("agent_tasks").sub_storage(self._session.session_scope)

        async def websearch_tool(ctx: RunContext, query: str) -> CommandTaskResult:
            return await self._websearch_service.websearch(query)

        tool = Tool(
            function=websearch_tool,
            name=websearch_chan.name(),
            description=websearch_chan.description(),
        )

        root_dir = self._storage.abspath()
        self._deps = create_default_deps(backend=LocalBackend(root_dir=root_dir))
        self._agent = create_deep_agent(
            instructions=self._instructions + self._inner_instructions(),
            model=os.environ["PYDANTIC_AI_MODEL"],
            include_todo=True,
            include_filesystem=True,
            include_subagents=True,
            include_skills=True,
            tools=[tool],
            output_type=TaskOutput,
            model_settings=AnthropicModelSettings(
                anthropic_thinking=BetaThinkingConfigEnabledParam(
                    budget_tokens=1000000,
                    type="enabled"
                )
            ),
        )

    def set_task_done_callback(self, callback):
        self._task_done_callback = callback

    @staticmethod
    def _inner_instructions() -> str:
        prompts = [
            f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        ]
        return "\n".join(prompts)

    def _get_task(self, task_id: str) -> Optional[Task]:
        tasks = self._list_tasks()
        for task in tasks:
            if task.id == task_id:
                return task
        return None

    def _list_tasks(self) -> List[Task]:
        if not self._storage.exists(".tasks.json"):
            return []
        meta_bytes = self._storage.get(".tasks.json")
        ll = json.loads(meta_bytes)
        res = []
        for item in ll:
            res.append(Task.model_validate(item))
        return res

    def _append_tasks(self, task: Task):
        tasks = self._list_tasks()
        tasks.append(task)

        prepare = []
        for t in tasks:
            prepare.append(t.model_dump())

        self._storage.put(".tasks.json", json.dumps(prepare, ensure_ascii=False, indent=4).encode("utf-8"))

    def _update_tasks(self, *tasks: Task):
        current_tasks = self._list_tasks()
        for i, t in enumerate(current_tasks):
            for task in tasks:
                if t.id == task.id:
                    current_tasks[i] = task

        prepare = []
        for t in current_tasks:
            prepare.append(t.model_dump())

        self._storage.put(".tasks.json", json.dumps(prepare, ensure_ascii=False, indent=4).encode("utf-8"))

    async def _run(self, task: Task):
        try:
            result = await self._agent.run(task.prompt, deps=self._deps)
            task.output = result.output
            task.status = "done"
        except asyncio.CancelledError as e:
            task.status = "cancelled"
            self._logger.warning(f"Task cancelled: {e}")
        except Exception as e:
            task.status = "error"
            task.error = str(traceback.format_exc())
            self._logger.error(f"Error running task {task.id}: {e}")
        finally:
            self._update_tasks(task)
            if self._task_done_callback:
                output = await self.get_output(task_id=task.id)
                await self._task_done_callback(task, output)

    async def start(self, name: str, prompt: str):
        task = Task(
            name=name,
            prompt=prompt,
            status="doing",
        )
        self._append_tasks(task)
        task._running = asyncio.create_task(self._run(task))

    async def rerun(self, task_id: str) -> CommandTaskResult:
        task = self._get_task(task_id=task_id)
        if not task:
            return CommandTaskResult(
                result=f"任务{task_id}不存在",
                observe=True,
            )
        task._running = asyncio.create_task(self._run(task))
        task.status = "doing"
        self._update_tasks(task)
        return CommandTaskResult(
            result=f"任务{task_id}已重新运行",
            observe=False,
        )

    async def get_output(self, task_id: str) -> Optional[TaskOutputWithFileContents]:
        task = self._get_task(task_id=task_id)

        if task:
            file_contents = {}
            for filename in task.output.filenames:
                content = self._storage.get(filename)
                file_contents[filename] = content.decode("utf-8")

            return TaskOutputWithFileContents(
                filenames=task.output.filenames,
                summary=task.output.summary,
                tips=task.output.tips,
                file_contents=file_contents,
            )
        return None

    async def context_messages(self):
        msg = Message.new(name=f"__agent_task_agent_task__")

        tasks = self._list_tasks()

        doing_tasks = [task for task in tasks if task.status == "doing"]
        done_tasks = [task for task in tasks if task.status == "done"]

        contents = []
        for task in tasks:
            contents.append(Text(text=f"任务ID：{task.id}，任务名：{task.name}，任务描述：{task.prompt}，状态：{task.status}"))

        msg.with_content(
            Text(text=f"当前正在任务总数: {len(tasks)}，正在处理任务数量: {len(doing_tasks)}，已完成任务数量: {len(done_tasks)}"),
            *contents,
        )
        return [msg]

    async def startup(self):
        tasks = self._list_tasks()

        updated = []
        for t in tasks:
            if t.status == "doing":
                t.status = "cancelled"
                updated.append(t)

        self._update_tasks(*updated)

    async def close(self):
        tasks = self._list_tasks()

        updated = []
        for t in tasks:
            if t.status == "doing":
                t.status = "cancelled"
                updated.append(t)

        self._update_tasks(*updated)


class AgentTaskProvider(Provider[AgentTaskService]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        ws = con.force_fetch(Workspace)
        session = con.force_fetch(Session)
        websearch_service = con.force_fetch(VolcWebsearchService)
        logger = con.force_fetch(LoggerItf)
        instructions = "你是一个研究助手，负责执行用户分配的后台任务用工具完成工作，并将结果保存到文件。"
        agent_id = "lynn"
        return AgentTaskService(
            ws=ws,
            session=session,
            logger=logger,
            websearch_service=websearch_service,
            instructions=instructions,
            agent_id=agent_id,
        )


agent_task_chan = new_channel(
    name="agent_task",
    description="启动后台任务执行复杂研究、分析和文件操作。任务完成后通过 context 自动通知结果。",
)


@agent_task_chan.build.command(blocking=False)
async def start(name: str, prompt: str):
    """
    Start a task with the given prompt in background, Once task finished, will call back agent.

    :param name: The name of the task
    :param prompt: The prompt of the task to start
    """
    service = CommandUtil.get_contract(AgentTaskService)
    return await service.start(name, prompt)


@agent_task_chan.build.command(blocking=False)
async def rerun(task_id: str) -> CommandTaskResult:
    """
    Rerun the task with the given id.

    :param task_id: The unique id of the task
    """
    service = CommandUtil.get_contract(AgentTaskService)
    return await service.rerun(task_id)


@agent_task_chan.build.context_messages
async def context_messages():
    service = CommandUtil.get_contract(AgentTaskService)
    return await service.context_messages()


@agent_task_chan.build.startup
async def startup():
    service = CommandUtil.get_contract(AgentTaskService)
    return await service.startup()


@agent_task_chan.build.close
async def close():
    service = CommandUtil.get_contract(AgentTaskService)
    return await service.close()
