import json
from typing import Optional

import aiohttp
from ghoshell_container import IoCContainer
from ghoshell_moss import Message, Text, PyChannel
from ghoshell_moss.core.concepts.channel import ChannelRuntime
from ghoshell_moss.core.concepts.command import CommandTaskResult


class VolcWebsearchChannel(PyChannel):
    def __init__(self, name: str, description: str, api_key: str) -> None:
        super().__init__(name=name, description=description, blocking=False)
        self._api_key = api_key

    def bootstrap(self, container: Optional[IoCContainer] = None) -> "ChannelRuntime":
        self.build.command()(self.websearch)
        return super().bootstrap(container)

    async def websearch(self, query: str) -> CommandTaskResult:
        """
        异步调用 feedcoopapi 的 web_search 接口

        Args:
            query: 搜索关键词（如"伊朗局势"）

        Returns:
            dict: 接口返回的 JSON 数据
        """
        # 接口URL
        url = "https://open.feedcoopapi.com/search_api/web_search"

        # 请求头配置
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}"
        }

        # 请求体数据
        payload = {
            "Query": query,
            "SearchType": "web",
            "Count": 3,
        }

        # 创建异步HTTP会话并发送请求
        async with aiohttp.ClientSession() as session:
            try:
                # 发送POST请求
                async with session.post(
                        url=url,
                        headers=headers,
                        json=payload  # aiohttp会自动将dict转为JSON字符串，无需手动json.dumps
                ) as response:
                    # 检查响应状态码
                    if response.status != 200:
                        raise Exception(f"请求失败，状态码: {response.status}, 响应内容: {await response.text()}")

                    # 解析JSON响应
                    result = await response.json()
                    res = []
                    for item in result.get("Result", {}).get("WebResults", []):
                        res.append({
                            "title": item["Title"],
                            "content": item["Content"],
                            "publish_time": item["PublishTime"],
                            "auth_info_des": item["AuthInfoDes"],
                        })

                    return CommandTaskResult(
                        result=res,
                        messages=[Message.new(name="__websearch_result__").with_content(
                            Text(text="基于搜索结果进行**整合分析**，而不仅仅是转述；以及此次结果react行为避免**继续搜索**。"),
                        )],
                        observe=True,
                    )

            except aiohttp.ClientError as e:
                raise Exception(f"网络请求错误: {str(e)}")
            except json.JSONDecodeError as e:
                raise Exception(f"响应JSON解析错误: {str(e)}")
            except Exception as e:
                raise Exception(f"请求异常: {str(e)}")


