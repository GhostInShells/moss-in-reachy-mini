import json
import os
from typing import List, Dict


from ghoshell_container import IoCContainer, Provider, INSTANCE
from ghoshell_moss import new_channel
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.concepts.command import CommandTaskResult


class VolcWebsearchService:
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    async def websearch(self, q: str, count: int) -> List[Dict]:
        import aiohttp
        url = "https://open.feedcoopapi.com/search_api/web_search"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {
            "Query": q,
            "SearchType": "web",
            "Count": count,
        }

        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(url=url, headers=headers, json=payload) as response:
                    if response.status != 200:
                        raise Exception(f"请求失败，状态码: {response.status}, 响应内容: {await response.text()}")

                    result = await response.json()
                    res = []
                    for item in result.get("Result", {}).get("WebResults", []):
                        res.append({
                            "title": item["Title"],
                            "content": item["Content"],
                            "publish_time": item["PublishTime"],
                            "auth_info_des": item["AuthInfoDes"],
                        })

                    return res

            except aiohttp.ClientError as e:
                raise Exception(f"网络请求错误: {str(e)}")
            except json.JSONDecodeError as e:
                raise Exception(f"响应JSON解析错误: {str(e)}")
            except Exception as e:
                raise Exception(f"请求异常: {str(e)}")


class VolcWebsearchProvider(Provider[VolcWebsearchService]):
    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> INSTANCE:
        api_key = os.environ.get("VOLC_WEBSEARCH_API_KEY", "")
        return VolcWebsearchService(api_key)


websearch_chan = new_channel(
    name="websearch",
)


@websearch_chan.build.command(blocking=False)
async def query(keyword: str, count: int=1) -> CommandTaskResult:
    """
    搜索互联网获取信息，返回标题、内容摘要、发布时间和来源

    :param keyword: 搜索关键词
    :param count: 搜索条数
    """
    service = CommandUtil.get_contract(VolcWebsearchService)
    res = await service.websearch(keyword, count)
    return CommandTaskResult(
        result=res,
        observe=True,
    )
