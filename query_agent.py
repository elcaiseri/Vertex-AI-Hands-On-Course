import asyncio

import agentplatform

from config import PROJECT_ID, REGION

client = agentplatform.Client(project=PROJECT_ID, location=REGION)
agent = client.runtimes.get(
    name="projects/.../locations/us-central1/reasoningEngines/..."
)


async def main():
    async for e in agent.async_stream_query(
        user_id="inv-001", message="راجع المطالبة C0091234 وأعطني توصية"
    ):
        print(e)


asyncio.run(main())
