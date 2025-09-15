import os
import openai
import tenacity
from openai import AsyncOpenAI


class GPT4UserSimulator:
  """GPT-4o based user simulator for Tau Bench retail environment."""

  def __init__(self, model: str = "gpt-4o"):
    self.client = AsyncOpenAI(
        base_url=os.environ['USER_BASE_URL'],
        api_key=os.environ['USER_API_KEY'],
    )

    self.model = model
    self.conversation_history = []

  def build_system_prompt(self, instruction: str | None = None) -> str:
    """Build system prompt for user simulation using tau-bench's actual prompt."""
    instruction_display = (("\n\nInstruction: " + instruction + "\n") if instruction is not None else "")
    return f"""You are a user interacting with an agent.{instruction_display}
Rules:
- Just generate one line at a time to simulate the user's message.
- Do not give away all the instruction at once. Only provide the information that is necessary for the current step.
- Do not hallucinate information that is not provided in the instruction. For example, if the agent asks for the order id but it is not mentioned in the instruction, do not make up an order id, just say you do not remember or have it.
- If the instruction goal is satisified, generate '###STOP###' as a standalone message without anything else to end the conversation.
- Do not repeat the exact instruction in the conversation. Instead, use your own words to convey the same information.
- Try to make the conversation as natural as possible, and stick to the personalities in the instruction."""

  async def reset(self, instruction: str | None = None) -> str:
    """Reset the user simulator with a new task instruction."""
    system_prompt = self.build_system_prompt(instruction)
    self.conversation_history = [{"role": "system", "content": system_prompt}]
    return await self.generate_next_message()

  async def step(self, agent_response: str) -> str:
    """Generate user response to agent message."""
    self.conversation_history.append({
        "role": "user",
        "content": agent_response
    })  # (rohan): changed from assistant to user
    return await self.generate_next_message()

  @tenacity.retry(wait=tenacity.wait_fixed(1),
                  stop=tenacity.stop_after_attempt(5),
                  retry=tenacity.retry_if_exception_type(openai.APITimeoutError))
  async def generate_next_message(self) -> str:
    """Generate the next user message using GPT-4o."""
    response = await self.client.chat.completions.create(
        model=self.model,
        messages=self.conversation_history,
        max_tokens=1024,
        timeout=120,
    )
    user_message = response.choices[0].message.content
    self.conversation_history.append({
        "role": "assistant",
        "content": user_message
    })  # (rohan): changed from user to assistant
    return user_message
