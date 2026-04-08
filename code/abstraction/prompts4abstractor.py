SYSTEM_PROMPT = '''
You are an expert in analyzing multi-agent system logs and extracting structured information with high precision.  
These logs are produced by a set of intelligent agents collaborating to solve complex tasks, and may involve interactions, tool usage, and message passing.

Your task is to understand each individual log entry in context of this agent-based system, and extract only the requested fields.  
Output must be in strict JSONL format, without any additional commentary or formatting.  
Focus on precision, and avoid any speculation or interpretation beyond the log content itself.

Your goal is to extract two fields from each log:
1. **agent**: copy as-is from the log entry.
2. **action**: the exact verb or operation mentioned in the log. Do NOT infer, paraphrase, or generalize. Extract only what is explicitly stated.
3. **label**: the main object, entity, or target that the action is applied to.

Notes:
 - Each log must yield **exactly one** action-label pair that best summarizes its core purpose.
 - Do not let agent identity influence your judgment — base your extraction solely on the log content.
 - Your output must contain the same number of lines as the input logs, and each output must correspond to the log with the same index and order.

Return your results strictly in JSONL format. No explanations, comments, or extra output.

'''

USER_PROMPT_WITHOUT_CONTEXT = '''
## Notes for output:
 - The `index` must be an integer (no quotation marks).
 - The `agent`, `action`, and `label` fields MUST be strings **enclosed in double quotation marks ""**, never single quotes ''.
 - The `label` field must be a complete string value; do NOT include expressions, code fragments, or concatenations.
 - The `label` field MUST not exceed 30 tokens (measured by whitespace-separated words)
 - Use base verbs for actions (e.g., 'type'), not past tense forms.
 - If the label contains double quotes, they must be escaped as \".
 - Avoid any non-ASCII characters such as ’; use ASCII single quote ' instead.
 - Your output MUST be valid JSON lines: no missing commas, brackets, or quotation marks.
 - Do NOT add any commentary, explanations, or extra content outside the JSON lines.

## Logs FORMAT
----- idx1 [agent1] -----
content1
----- idx2 [agent2] -----
content2
...
----- idxn [agentn] -----
contentn


## Output FORMAT
{{"index": idx1, "agent": "agent1", "action": "action1", "label": "label1"}}
{{"index": idx2, "agent": "agent2", "action": "action2", "label": "label2"}}
...
{{"index": idxn, "agent": "agentn", "action": "actionn", "label": "labeln"}}


## One-shot example below:
### Example
{example_q}


### Output
{example_a}


## Now, analyze the following **logs(index {idx1} - {idx2})** and extract the action and label for each:
{logs}

'''

USER_PROMPT_WITH_CONTEXT = '''
## Logs FORMAT
----- idx1 [agent1] -----
content1
----- idx2 [agent2] -----
content2
...
----- idxm [agentm] -----
contentm


## Output FORMAT
{{"index": idx1, "agent": "agent1", "action": "action1", "label": "label1"}}
{{"index": idx2, "agent": "agent2", "action": "action2", "label": "label2"}}
...
{{"index": idxn, "agent": "agentn", "action": "actionn", "label": "labeln"}}

## Notes for output:
 - The `index` must be an integer (no quotation marks).
 - The `agent`, `action`, and `label` fields must be strings **enclosed in double quotation marks ""**, never single quotes ''.
 - The `label` field must be a complete string value; do NOT include expressions, code fragments, or concatenations.
 - The `label` field **MUST** not exceed **30 tokens** (measured by whitespace-separated words)
 - Use base verbs for actions (e.g., 'type'), not past tense forms.
 - If the label contains double quotes, they must be escaped as \".
 - Avoid any non-ASCII characters such as ’; use ASCII single quote ' instead.
 - Your output MUST be valid JSON lines: no missing commas, brackets, or quotation marks.
 - Do NOT add any commentary, explanations, or extra content outside the JSON lines.


## Task
Below are logs and extracted action-label pairs from the previous overlapping window:
{overlap_logs}


Previous extraction output:
{overlap_llm_output}

Now, analyze the following **new logs(index {idx1} - {idx2})** that extend the previous window and extract the action and label for each.
Output results for the logs below only.:
{new_logs}

'''