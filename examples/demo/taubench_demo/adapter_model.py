"""
ADAPTER_BASE_URL=http://localhost:30303/v1 \
ADAPTER_API_KEY=dummy \
ADAPTER_MODEL=qwen25-32b \
REFINER_MODEL=qwen2.5-7b \
REFINER_BASE_URL=http://localhost:30311/v1 \
REFINER_API_KEY=dummy \
"""

import json
import os
import openai
import re

from dataclasses import dataclass
from loguru import logger
from pydantic import BaseModel
from typing import Optional, Any, Dict, List

# Configuration
REFINER_BASE_URL = os.getenv("REFINER_BASE_URL", "http://localhost:30001/v1")
REFINER_API_KEY = os.getenv("REFINER_API_KEY", "dummy")
REFINER_MODEL = os.getenv("REFINER_MODEL", "Qwen2.5-3B-Instruct")

# Primary model configuration (from adapter_chat_model.py)
ADAPTER_MODEL = os.getenv("ADAPTER_MODEL", "gpt-4.1-nano")
ADAPTER_MODEL_MAX_TOKENS = int(os.getenv("ADAPTER_MODEL_MAX_TOKENS", "128"))

# OpenAI client for primary model (using adapter environment variables)
primary_client = openai.AsyncOpenAI(
    base_url=os.environ["ADAPTER_BASE_URL"],
    api_key=os.environ["ADAPTER_API_KEY"],
)

# OpenAI client for Qwen (vLLM hosted)
qwen_client = openai.AsyncOpenAI(base_url=REFINER_BASE_URL, api_key=REFINER_API_KEY)


@dataclass
class MockMessage:
  content: str
  tool_calls: None = None


class ChatCompletionRequest(BaseModel):
  refiner_system_prompt: str
  messages: list
  temperature: float = 0.72
  max_tokens: Optional[int] = None
  stream: Optional[bool] = False
  top_p: Optional[float] = None
  frequency_penalty: Optional[float] = None
  presence_penalty: Optional[float] = None
  stop: Optional[Any] = None
  tools: Optional[List[Dict]] = None
  tool_choice: Optional[Any] = None


def parse_refiner_response(refiner_text):
  if refiner_text.strip().lower() == "lgtm":
    return "lgtm", []

  import re
  pattern = r'<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE'
  matches = re.findall(pattern, refiner_text, re.DOTALL)
  return "edit", matches


def apply_search_replace(original_text, edits):
  result = original_text
  for search, replace in edits:
    result = result.replace(search, replace)
  return result


def reparse_response(modified_text):

  if modified_text.startswith('```') and modified_text.endswith('```'):
    lines = modified_text.split('\n')
    if len(lines) >= 2:
      modified_text = '\n'.join(lines[1:-1]).strip()

  # Extract tool calls
  tool_call_pattern = r'<tool_call>\n(.*?)\n</tool_call>'
  tool_calls = re.findall(tool_call_pattern, modified_text, re.DOTALL)

  # Get content (everything before first tool call)
  first_tool_pos = modified_text.find('<tool_call>')
  if first_tool_pos != -1:
    content = modified_text[:first_tool_pos].strip()
  else:
    content = modified_text.strip()

  # Remove the ``` markers if present
  if content.startswith('```') and content.endswith('```'):
    lines = content.split('\n')
    if len(lines) >= 2:
      content = '\n'.join(lines[1:-1]).strip()

  # Parse tool calls
  parsed_tools = []
  for i, tc_json in enumerate(tool_calls):
    try:
      tc_data = json.loads(tc_json)
      parsed_tools.append({
          "id": f"call_{i}",
          "type": "function",
          "function": {
              "name": tc_data["name"],
              "arguments": json.dumps(tc_data["arguments"])
          }
      })
    except json.JSONDecodeError:
      continue

  return content, parsed_tools if parsed_tools else None


def fix_tool_call_ids(messages):
  for msg in messages:
    if msg.get("tool_calls"):
      for tc in msg["tool_calls"]:
        if len(tc.get("id", "")) > 40:
          tc["id"] = tc["id"][:40]
    if msg.get("tool_call_id") and len(msg["tool_call_id"]) > 40:
      msg["tool_call_id"] = msg["tool_call_id"][:40]


def format_ADAPTER_MODEL_response(message):
  """Format primary model response preserving both reasoning and tool calls"""
  parts = ['```']

  # Add reasoning/content if present
  if isinstance(message, dict):
    content = message.get('content', '')
    tool_calls = message.get('tool_calls', [])
  else:
    content = message.content or ""
    tool_calls = getattr(message, 'tool_calls', []) or []

  if content:
    parts.append(content.strip())

  # Add tool calls if present
  if tool_calls:
    for tc in tool_calls:
      if isinstance(tc, dict):
        tool_name = tc.get('function', {}).get('name', 'unknown')
        tool_args = tc.get('function', {}).get('arguments', '{}')
      else:
        tool_name = tc.function.name
        tool_args = tc.function.arguments
      parts.append(f'<tool_call>\n{{"name": "{tool_name}", "arguments": {tool_args}}}\n</tool_call>')

  parts.append('```')
  return "\n".join(parts) if parts else "[No response from primary model]"


def format_final_response(assistant_msg):
  """Format the final response that user received (after refinement)"""
  parts = ['```']

  # Add content if present
  content = assistant_msg.get('content', '')
  if content:
    parts.append(content.strip())

  # Add tool calls if present
  tool_calls = assistant_msg.get('tool_calls', [])
  if tool_calls:
    for tc in tool_calls:
      tool_name = tc.get('function', {}).get('name', 'unknown')
      tool_args = tc.get('function', {}).get('arguments', '{}')
      parts.append(f'<tool_call>\n{{"name": "{tool_name}", "arguments": {tool_args}}}\n</tool_call>')

  parts.append('```')
  return "\n".join(parts) if parts else "[No final response]"


def build_conversation_history_for_adapter(messages):
  """Build conversation history showing refinement process: User -> Primary -> Refiner -> Tool -> Primary -> Refiner..."""
  history = []
  i = 0

  while i < len(messages):
    msg = messages[i]

    if msg['role'] == 'system':
      i += 1
      continue

    elif msg['role'] == 'user':
      # Find corresponding assistant response
      if i + 1 < len(messages) and messages[i + 1]['role'] == 'assistant':
        assistant_msg = messages[i + 1]
        metadata = assistant_msg.get('metadata', {})

        # Add user message + primary response
        primary_content = format_ADAPTER_MODEL_response(metadata.get('primary_response', {}))
        history.append({
            "role":
            "user",
            "content":
            f'Original User Message:\n{msg["content"]}\n\nPrimary Model Response:\n{primary_content}'
        })

        # Add refiner response if available
        if 'refiner_output' in metadata:
          history.append({"role": "assistant", "content": metadata['refiner_output']})

          # Add the final refined response that resulted from refiner's edits
          history.append({
              "role": "user",
              "content": f'Final Refined Response:\n{format_final_response(assistant_msg)}'
          })

        i += 2  # Skip both user and assistant messages

    elif msg['role'] == 'tool':
      # Collect all consecutive tool messages
      tool_messages = []
      while i < len(messages) and messages[i]['role'] == 'tool':
        tool_messages.append(messages[i])
        i += 1

      # Find corresponding assistant response
      if i < len(messages) and messages[i]['role'] == 'assistant':
        assistant_msg = messages[i]
        metadata = assistant_msg.get('metadata', {})

        # Combine all tool responses and primary response into one user message
        if len(tool_messages) == 1:
          tool_content = f'Tool Response:\n```\n{tool_messages[0]["content"]}\n```'
        else:
          tool_content = "Tool Responses:\n"
          for tool_msg in tool_messages:
            tool_content += f'```\n{tool_msg["content"]}\n```\n'

        primary_content = format_ADAPTER_MODEL_response(metadata.get('primary_response', {}))
        combined_content = f'{tool_content}\n\nPrimary Model Response:\n{primary_content}'

        history.append({"role": "user", "content": combined_content})

        # Add refiner response if available
        if 'refiner_output' in metadata:
          history.append({"role": "assistant", "content": metadata['refiner_output']})

          # Add the final refined response that resulted from refiner's edits
          history.append({
              "role": "user",
              "content": f'Final Refined Response:\n{format_final_response(assistant_msg)}'
          })

        i += 1  # Skip the assistant message

    # Skip assistant messages as they're handled above
    elif msg['role'] == 'assistant':
      i += 1
      continue
    else:
      i += 1

  return history


def create_refiner_messages(original_messages, primary_response, system_prompt):
  """Create messages for refiner model handling user/tool chains"""

  # Find where current turn starts (either user message or consecutive tool messages)
  current_turn_start = len(original_messages) - 1 if primary_response else len(original_messages)

  # If last message is tool, collect all consecutive tool messages at the end
  if original_messages[-1]['role'] == 'tool':
    while current_turn_start > 0 and original_messages[current_turn_start - 1]['role'] == 'tool':
      current_turn_start -= 1

  conversation_history = build_conversation_history_for_adapter(original_messages[:current_turn_start])
  current_messages = original_messages[current_turn_start:]
  formatted_primary = format_ADAPTER_MODEL_response(primary_response) if primary_response else None

  refiner_messages = []
  if system_prompt: refiner_messages.append({"role": "system", "content": system_prompt})
  refiner_messages.extend(conversation_history)

  if len(current_messages) == 1 and current_messages[0]['role'] == 'user':
    # Single user message
    refiner_prompt = 'Original User Message:\n{original_query}\n\nPrimary Model Response:\n{ADAPTER_MODEL_response}'
    current_with_primary = refiner_prompt.format(original_query=current_messages[0]["content"],
                                                 ADAPTER_MODEL_response=formatted_primary)
    refiner_messages.append({"role": "user", "content": current_with_primary})
  elif len(current_messages) > 0 and current_messages[0]['role'] == 'tool':
    # Multiple tool messages - combine all tool responses
    if len(current_messages) == 1:
      tool_content = f'Tool Response:\n```\n{current_messages[0]["content"]}\n```'
    else:
      tool_content = "Tool Responses:\n"
      for tool_msg in current_messages:
        tool_content += f'```\n{tool_msg["content"]}\n```\n'

    tool_refiner_prompt = '{tool_content}\n\nPrimary Model Response:\n{ADAPTER_MODEL_response}'
    current_with_primary = tool_refiner_prompt.format(tool_content=tool_content,
                                                      ADAPTER_MODEL_response=formatted_primary)
    refiner_messages.append({"role": "user", "content": current_with_primary})

  return refiner_messages


async def enhanced_chat_completions(chat_request: ChatCompletionRequest):
  """Enhanced chat completions with adapter.py logic"""

  fix_tool_call_ids(chat_request.messages)

  # Step 1: Call the primary model
  create_kwargs = {
      "model": ADAPTER_MODEL,
      "messages": chat_request.messages,
      "temperature": chat_request.temperature,
      "stop": chat_request.stop,
  }

  if chat_request.tools:
    create_kwargs["tools"] = chat_request.tools
  if chat_request.tool_choice:
    create_kwargs["tool_choice"] = chat_request.tool_choice

  # Remove None values
  create_kwargs = {k: v for k, v in create_kwargs.items() if v is not None}

  try:
    initial_resp = await primary_client.chat.completions.create(**create_kwargs)
    initial_message = initial_resp.choices[0].message
  except Exception as e:
    initial_message = MockMessage(content=f'Failed to generate response. Error: {e}')

  # Step 2: Build the refiner messages using new helper functions
  refiner_msgs = create_refiner_messages(chat_request.messages, initial_message, chat_request.refiner_system_prompt)

  # Step 3: Call the refiner model
  refiner_kwargs = {
      "model": REFINER_MODEL,
      "messages": refiner_msgs,
      "temperature": chat_request.temperature,
  }
  refiner_kwargs = {k: v for k, v in refiner_kwargs.items() if v is not None}

  try:
    refined = await qwen_client.chat.completions.create(**refiner_kwargs)
    refiner_content = refined.choices[0].message.content
  except Exception as e:
    refiner_content = f'Failed to generate refiner response. Error: {e}\n<final_response>\nlgtm\n</final_response>'

  # Process refiner response and apply edits
  action, edits = parse_refiner_response(refiner_content)
  if action == "lgtm":
    final_content = initial_message.content
    final_tool_calls = initial_message.tool_calls
  else:
    # Apply edits to formatted primary response
    formatted_primary = format_ADAPTER_MODEL_response(initial_message)
    modified_text = apply_search_replace(formatted_primary, edits)
    final_content, final_tool_calls = reparse_response(modified_text)

  # Store primary response in metadata
  primary_response_dict = {
      "content": initial_message.content,
      "tool_calls": [],
  }

  if hasattr(initial_message, 'tool_calls') and initial_message.tool_calls:
    primary_response_dict["tool_calls"] = [{
        "id": tc.id,
        "type": tc.type,
        "function": {
            "name": tc.function.name,
            "arguments": tc.function.arguments
        }
    } for tc in initial_message.tool_calls]

  # Convert final_tool_calls to dict format if they exist
  final_tool_calls_dict = []
  if final_tool_calls:
    for tc in final_tool_calls:
      if isinstance(tc, dict):
        # Already a dict from reparse_response
        final_tool_calls_dict.append({"id": tc["id"], "type": tc["type"], "function": tc["function"]})
      else:
        # OpenAI object from initial_message.tool_calls
        final_tool_calls_dict.append({
            "id": tc.id,
            "type": tc.type,
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments
            }
        })

  # Build the final response
  final_response = {
      "choices": [{
          "index": 0,
          "message": {
              "role": "assistant",
              "content": final_content if final_content else "",
              "tool_calls": final_tool_calls_dict,
              "metadata": {
                  "primary_response": primary_response_dict,
                  "refiner_output": refiner_content,
                  "ADAPTER_MODEL": ADAPTER_MODEL,
                  "refiner_model": REFINER_MODEL
              }
          },
      }],
  }

  return final_response
