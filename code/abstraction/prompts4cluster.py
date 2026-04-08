PROMPT4ACTION_CLUSTER = '''
I have a set of actions performed by agents named {agent_name}.
Please analyze and cluster these actions strictly and reasonably based on their **identical semantic meaning** (e.g., click, search and type).

For the output, use a list format where each cluster is represented as a tuple containing similar actions, like this:
[(action1, action2, action3), (action4, action5), (action6,)].


Below are actions.
{actions}

**Constraints**
 - All tuples, even if they contain only one element, must use the (element,) format. This way, single-element tuples won’t be interpreted as strings.
 - Do **not** include any explanation, extra text, or commentary—strictly follow the format.
 - Each action must be enclosed in double quotes.
 - For the agent **MagenticOneOrchestrator**, the action **plan** should be considered a separate category.


Now **ONLY** output the results.
'''

PROMPT4LABEL_CLUSTER = '''
I have a set of labels associated with actions{actions} performed by agents named {agent_name}.
Please analyze and cluster these labels strictly and reasonably by their **identical semantic meaning**, ignoring wording or formatting differences.

Output must be strictly in a list format, where each cluster is represented as a tuple containing similar labels, different cluster is separated by ',' like this:
[(label1, label2, label3), (label4, label5), (label6,)].

Below are the labels with their corresponding actions:
{labels}

**Constraints**
 - All tuples, even if they contain only one element, must use the (element,) format. This way, single-element tuples won’t be interpreted as strings.
 - Do **not** include any explanation, extra text, or commentary—strictly follow the format.
 - Each label must be enclosed in double quotes.
 - Labels that have the same meaning or represent the same functional operation must be in the same tuple, even if they have small format differences.
 - Ignore any punctuation differences (e.g., ".", ",", "_", "-", ":", ";", quotation marks) when determining similarity.
 - Ignore trailing meta text such as “into 0 characters out of 2000”, “into the browser bar”, etc. when clustering.
 - If a label contains specific **contextual, source, or system information** that differentiates it from generic labels, it should be clustered separately. This should be determined based on functional meaning, not exact wording.
 - When placing labels in clusters, use the original labels exactly as provided, but determine similarity based on their main content ignoring any trailing instructional or meta text.

Now **ONLY** output the results.
'''
