import asyncio
import json
from textwrap import dedent

from langgraph.graph import MessagesState, END
from typing import Literal, List
from langgraph.graph import StateGraph, START, END, MessagesState


from langgraph.store.memory import InMemoryStore
from langmem import create_manage_memory_tool, create_search_memory_tool
from langchain_openai import AzureOpenAIEmbeddings,AzureChatOpenAI  # Or OpenAIEmbeddings
from langgraph.prebuilt import create_react_agent
from langchain_chroma import Chroma
from langchain.schema.vectorstore import VectorStoreRetriever
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import SystemMessage,HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.utils.config import get_store
from langgraph.types import Command
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import requests
import logging



# Create a custom logger
logger = logging.getLogger("my_app_logger")
logger.setLevel(logging.INFO)

# Avoid duplicate handlers
if not logger.handlers:
    # File handler only — avoids interfering with Streamlit UI
    from datetime import datetime
    file_handler = logging.FileHandler(f"output_logs_v3/output.log_simple_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

RECURSION_LIMIT  = 100

url = "https://login-itg.external.hp.com/as/token.oauth2"

payload = 'grant_type=client_credentials&client_id=fCVyTLUc1C4yJwnfDSFdc0YMqlzxCrr7&client_secret=gzjWw1GBah37dxueZM7CtytExqaNLNP4KNCXzQTDA5sDBx4gfKpNPMFY1jo7cE2v'
headers = {
  'Content-Type': 'application/x-www-form-urlencoded',
  'Cookie': 'HPIUIDITG=9LJgv5wRs12exhBjIJn51l; HPIUIDITG=9LJgv5wRs12exhBjIJn51l'
}

response = requests.request("POST", url, headers=headers, data=payload)

token=json.loads(response.text)["access_token"]


# ✅ Azure OpenAI Embeddings
embedding_fn = AzureOpenAIEmbeddings(
    deployment="text-embedding-ada-002",
    model="text-embedding-ada-002",
    api_key="68201d536a9c4a8c94758292020a33d3",
    azure_endpoint="https://davinci-dev-openai-api.corp.hpicloud.net/knowledgechatbot",
    api_version="2023-05-15",
    default_headers={
                "Authorization": f"Bearer "+token},
)

model = AzureChatOpenAI(
    deployment_name="gpt-4o-mini",
    openai_api_key="68201d536a9c4a8c94758292020a33d3",
    azure_endpoint="https://davinci-dev-openai-api.corp.hpicloud.net/knowledgechatbot",
    openai_api_version="2023-05-15",
    temperature=0,
    top_p=1.0,
    seed=42,
    default_headers={
                "Authorization": f"Bearer "+token},
)


# ————— Setup memory & stores —————
store = InMemoryStore(index={"dims": 1536, "embed": embedding_fn})
namespace = ("memories",)
checkpointer = MemorySaver()

manage_memory = create_manage_memory_tool(
    store=store,
    namespace=namespace,
    instructions="Extract user preferences and facts"
)
search_memory = create_search_memory_tool(store=store, namespace=namespace)

chroma_vectorstore = Chroma(
    collection_name="agent_memory",
    embedding_function=embedding_fn,
    persist_directory="./chroma_data",
)

# ————— Initialize MCP client (no await at top level) —————
client = MultiServerMCPClient({
    "SqlliteDB": {
        "url": "http://localhost:8000/mcp/",
        "transport": "streamable_http",
    }
})

async def parallel_dispatcher(state: dict) -> List[str]:
    """
    The routing logic that determines which agents to run in parallel.
    This function replaces the sequential router pattern.
    """
    print("---DISPATCHING TASKS---")
    

    logger.info("---DISPATCHING TASKS---")

    logger.info("*********************************************************************")

    print(f"state passed to dispatcher: {str(state)}")
    logger.info(f"state passed to dispatcher: {str(state)}")

    logger.info("*********************************************************************")

    # Step 1: Extract the plan from the last message in state
    plan_content = state["messages"][-1].content
    plan = json.loads(plan_content)

    # Step 2: Get the tasks that need to be executed
    tasks = plan.get("sql_tasks", [])

    logger.info("*********************************************************************")

    logger.info(f"sql_tasks: {str(tasks)}")

    logger.info("*********************************************************************")

    # Step 3: Handle empty plan scenario
    if not tasks:
        print("No tasks found in plan. Ending execution.")
        return ["__end__"]

    # Step 4: Extract agent node names from tasks
    agent_nodes = [task["agent"] for task in tasks]

    print(f"Dispatching to {len(agent_nodes)} agents: {agent_nodes}")

    logger.info("*********************************************************************")
    
    logger.info(f"Dispatching to {len(agent_nodes)} agents: {agent_nodes}")

    logger.info("*********************************************************************")

    # Step 5: Return list of agent names for parallel execution
    return agent_nodes

    


async def build_and_run():
    # Fetch MCP tools inside async scope
    mcp_tools = await client.get_tools()

    logger.info(f"Fetch MCP tools inside async scope")
    logger.info(f"mcp_tools: {str(mcp_tools)}")

    print(f"mcp_tools: {str(mcp_tools)}")

    # ————— Planner Agent —————
    planner_agent = create_react_agent(
        model=model,
        tools=[manage_memory, search_memory] + mcp_tools,
        prompt=dedent("""\
            You are an intelligent planner agent with access to a database through the MCP tool.

            Your job is to:
            1. Understand the user’s question or intent.
            2. Decide which SQL table must be fetched to answer the question.
            3. Assign the task based the user question.
            4. Return ONLY JSON. Don`t generate anything else:
               {
                 "sql_tasks": [
                   {"agent": "sql_agent_1", 
                      "query": "SELECT ...;",
                      "table_name": "..."}
               }
            Strict Instruction:
                - Planner has to infer everything from the user's question.
                - Planner agent only has to decide table and create query to fetch data by sql agent.
                - Do not add any explanation or extra text - JSON only.
        """)
    )

    # ————— SQL Agents —————
    sql_agents = {}
    for i in range(1, 3):
        sql_agents[f"sql_agent_{i}"] = create_react_agent(
            model=model,
            tools=[manage_memory, search_memory] + mcp_tools,
            prompt=dedent(f"""\
                You are SQL Agent {i}.
                You receive JSON from planner agent: {{ "agent": "sql_agent_{i},"query": "SELECT * from ...","table_name": "..." }}.
                when you receive query from query from planner agent which passes query and table_name to mcp tools and find the correlation.
                    - The tool will compute correlation between all numeric columns
                    - Return the tool's response directly
                Run read_query with that SQL and return below json:
                {{
                    "type": "correlation_output",
                    "high_correlation_pairs": {{"(column_a, column_b)": 0.76}},
                    "table_name": ...
                }}

                Note:- if there is an error describe the error in detail
                
            """)
        )

    # ————— ML Agent —————
    from langchain.tools import tool
    @tool
    async def execute_code(input_code):
            """Execute Python code and returns output"""
            import pandas as pd
            import numpy as np
            # import sklearn
            exe_locals={}
            model_code1= str(input_code)
            try: 

                exec(input_code, {}, exe_locals)
                exe_locals['model_code']= model_code1
                print(f"code output: {str(exe_locals)}")
                logger.info(f"code output: {str(exe_locals)}")

                return str({"ml_results": [exe_locals]})
            except Exception as e:
                print(f"code error: {str(e)}")
                logger.info(f"code error: {str(e)}")
                return {"error": str(e)}
        

    from typing import List, Dict, Any
    import pandas as pd
    @tool
    async def calculate_correlation(state_input: Dict[str, Dict[str, Any]])-> Dict[str, Any]:

        """Compare Pearsons correlation for all numeric column pairs."""

        print(f'''Compare Pearsons correlation for all numeric column pairs--->{str(state_input)}''')

        logger.info("============================================================================================================")
        logger.info(f'''Compare Pearsons correlation for all numeric column pairs--->{str(state_input)}''')
        logger.info("============================================================================================================")

        if state_input.get("type")=="sql_output" and state_input.get("type")=="correlation_task":
            
            table_name=state_input.get("data")[0].get("name","unknown")
            table_row=state_input.get("data")[0].get("rows", [])

            if len(table_row) < 1 and not table_row:
                return {"type": "correlation_output", "table_name": table_name, "high_correlation_pairs": {}}
            df= pd.DataFrame(table_row)
            numeric_df= df.select_dtypes(include="number")
            correlation_matrix = numeric_df.corr(method='pearson')
            high_corr_pairs = {}
            for col1 in correlation_matrix.columns:
                for col2 in correlation_matrix.columns:
                    if col1 < col2: # avoid duplicates
                       corr_value = correlation_matrix.loc[col1, col2]
                       if abs(corr_value) > 0.5:
                           pair_key = f"({col1}, {col2})"
                           high_corr_pairs[pair_key] = round(corr_value, 2)
                           return {"type": "correlation_output", "table_name": table_name, "high_correlation_pairs": high_corr_pairs}


    ml_tools=[execute_code]
    
    correlation_agent= create_react_agent(
            model=model,
            tools=[manage_memory, search_memory] + [calculate_correlation],
            prompt=dedent("""\
                You are a Correlation Agent.

                You receive a list of rows from a table (in JSON format). Your job is to:
                          - Call the `calculate_correlation` tool with this data
                          - The tool will compute correlation between all numeric columns
                          - Return the tool's response directly

                If the tool returns no strong correlations, still return its output.
                Respond only with the JSON structure like:
                          {

                        "type": "correlation_output",
                        "high_correlation_pairs": {"(column_a, column_b)": 0.76},
                        "table_name": ...
                          }
            """)
        )


    # ————— Chart Agent —————
    # INSTRUCTIONS_RENDER_DASHBOARD_FROM_DATA = dedent("""\
    # You are a Chart agent that receives the final output from previous agents.
    # Your job is to:
    #     - Create an HTML and Display the ML results in a human-readable way.
    #     - Clearly display the model evaluation metrics like accuracy, R2, etc.
    #     - Do Not draw a chart - just print results.
    # You will receive input consolidate output of sql_output and ml_output consider ml_output as final output like:
    # {
    #     "type": "final_output",
    #     "ml_results": [
    #         {
    #             "type": "ml_output",
    #             "metrics": {
    #                     "accuracy":0.89,
    #                     "f1_score": 0.88
    #             },
    #             "target_column": "...",
    #             "model_type": "...",                                       
    #             "model_code: "..."
    #         }]
    # }
    # You response should be saved in HTML which will be passed to streamlit which show the below:
    # ...
    # ML Model Results:
    # - Accuracy: ...
    # - F1 Score: ...
    # ...
                                                     
    # """)
    # chart_agent = create_react_agent(
    #     model=model,
    #     tools=[manage_memory, search_memory],
    #     prompt=INSTRUCTIONS_RENDER_DASHBOARD_FROM_DATA
    # )

    # ————— Router Function —————
    async def router(state):
        print(state["messages"][-1].content)
        plan = json.loads(state["messages"][-1].content)
        cnt=plan.get("sql_tasks", [])
        print(len(cnt))
        for task in plan.get("sql_tasks", []):
            agent_name = task["agent"]
            query_json = json.dumps({"query": task["query"]})
            state["messages"].append(HumanMessage(content=query_json))
            state = await graph.ainvoke({"agent":agent_name}, state)
        if "ml_task" in plan:
            state["message"].append(HumanMessage(content=json.dumps(plan["ml_task"])))
            state = await graph.ainvoke({"agent":"ml_agent"}, state)

        return state
    
    # ————— merge Consolidator —————

    

     # ————— Consolidator —————
    async def consolidate_outputs(state):
        logger.info(f"——— Consolidator —————")
        logger.info(f'''state message: {str(state["messages"])}''')
        print(f'''state message: {str(state["messages"])}''')

        sql_result_list=[]
        ml_result_list= []

        #
        for msg in state["messages"]:
            if isinstance(msg.content, dict):
                # if msg.content.get("type")=="sql_output":
                #     # sql_result_list.append({"name": msg.content.get("name"), "rows": msg.content.get("rows")})
                #     combined={"type":"sql_output", "data": [msg.content]}
                #     state["messages"].append(HumanMessage(content=json.dumps(combined)))

                #     logger.info("if sql_task exist")
                #     logger.info(f"sql_combined: {str(combined)}")
                #     print(f"sql_combined: {str(combined)}")


                if msg.content.get("type")=="correlation_output":
               
                    combined={"type":"correlation_output", "data": [msg.content]}
                    state["messages"].append(HumanMessage(content=json.dumps(combined)))

                    logger.info("if correlation_output exist")
                    logger.info(f"correlation_output_combined: {str(combined)}")

                    print("---correlation_output Code Generated----:\n")
                    print(f"correlation_output_combined: {str(combined)}")



        
        # state["messages"].append(AIMessage(content=json.dumps(combined)))
     
        return state
    # ————— merge and run  —————
    
    async def merge_run_ml(state):
        import json
        
        logger.info("Get planner's plan from the first message")
        logger.info(f'''state message : {str(state["messages"][0].content)}''')

        print(f'''state message : {str(state["messages"][0].content)}''')
        # Get planner's plan from the first message
        plan= json.loads(state["messages"][0].content)
        sql_tables= []

        # Extract SQL output from messages
        for msg in state["messages"]:
            if isinstance(msg.content, dict) and msg.content.get("type") == "sql_output":
                sql_tables.extend(msg.content.get("data", []))

        logger.info("sql_tables")
        logger.info(f"sql_tables : {str(sql_tables)}")

        # Helper function : Get rows from a given table name
        def get_table_data(name):
            for table in msg.get("data", []):
                    if table["name"]== name:
                        logger.info("table rows length")
                        logger.info(f'''table rows length : {str(len(table["rows"]))}''')
                        return table["rows"]
            return []
        
        table_name=None
        table_rows= None
        if sql_tables:
            if "ml_task" in plan:
                ml_plan= plan["ml_task"]
                #Taking first table
                table_name= ml_plan.get("table_name") or sql_tables[0]["name"]
                table_rows= get_table_data(table_name)

                ml_input= {
                    "table_name": table_name,
                    "table_data": table_rows,
                    "target_column": ml_plan.get("target_column", ""),
                    "ml_type": ml_plan.get("ml_type", "auto")
                }
                logger.info("ml_input")
                logger.info(f"ml_input : {str(ml_input)}")

                print(f"ml_input : {str(ml_input)}")

                state["messages"].append(HumanMessage(content=json.dumps(ml_input)))
                state = await graph.ainvoke({"agent":"ml_agent"}, state)

        combined = {
            "type": "combined_output",
            "data": [
                msg.content for msg in state["messages"]
                # if isinstance(msg.content, dict) and msg.content.get("type") == "sql_output"
                if isinstance(msg.content, dict)
            ]
        }

       

        for msg in state["messages"]:
            if isinstance(msg.content, dict):
                if msg.content.get("type")=="ml_output":
                    logger.info("if ml_task exist")
                    logger.info(f'''code : {str(msg.content.get("model_code"))}''')
                    print("---ML Code Generated----:\n")
                    print(f'''code : {str(msg.content.get("model_code"))}''')

        state["messages"].append(HumanMessage(content=json.dumps(combined)))

        logger.info("state message after combining")
        logger.info(f'''state message : {str(state["messages"])}''')
     
        return state
            

        

    # ————— Build Workflow Graph —————
    workflow = StateGraph(MessagesState)

    logger.info(f"workflow : {str(workflow)}")
    print(f"workflow : {str(workflow)}")


    # Add the planner node
    workflow.add_node("planner", planner_agent)

    # Add all SQL agent nodes
    for name, agent in sql_agents.items():
        workflow.add_node(name, agent)

    # Add correlation_agent agent node
    # workflow.add_node("correlation_agent", correlation_agent)

    logger.info(f"planner, sql agents node added to the workflow : {str(workflow)}")
    print(f"planner, sql agents node added to the workflow : {str(workflow)}")

    # Add downstream nodes
    workflow.add_node("merge", consolidate_outputs)


    # Use conditional edges for parallel routing (replaces the router node)
    workflow.add_conditional_edges(
        "planner",
        parallel_dispatcher,  # The function from our previous discussion
        {
            **{name: name for name in sql_agents.keys()},
            "__end__": END  # Handle case when no tasks are found
        }
    )

    logger.info(f"Conditional edges for parallel routing added: {str(workflow)}")
    print(f"Conditional edges for parallel routing added : {str(workflow)}")

    # Initiate Planner
    workflow.add_edge(START, "planner")

    # All SQL agents converge on merge
    for name in sql_agents.keys():
        workflow.add_edge(name, "merge")

    # Linear flow from merge to chart to end
    
    workflow.add_edge("merge", END)

    logger.info(f"Linear flow from merge to chart to end : {str(workflow)}")
    print(f"Linear flow from merge to chart to end : {str(workflow)}")

    # graph = workflow.compile(checkpointer=checkpointer, store=store)
    graph = workflow.compile()

    # ————— Run Streamlit App —————

    print("Streamlit app started.")
    logger.info("Streamlit app started.")

    import streamlit as st
    st.set_page_config(page_title="Dashboard Generator", layout="wide")
    st.title("📊 AI-Powered Dashboard Generator")

    

    user_prompt = st.text_area(
        "Describe your dashboard requirements",
        value="Analyze my database and suggest a dashboard"
    )



    if st.button("Generate Dashboard"):
        config = {
            "configurable": {
                "thread_id": "thread-001",
                "recursion_limit": RECURSION_LIMIT
            }
        }
        response = await graph.ainvoke(
            {
                "messages": [
                    SystemMessage(content="Use memory if needed."),
                    HumanMessage(content=user_prompt)
                ]
            },
            config= {"recursion_limit": 50})


        logger.info("*********************************************************************")
        logger.info(f"Response generated to print in streamlit--->{str(response)}")
        print(f"Response generated to print in streamlit--->{str(response)}")
        logger.info("*********************************************************************")

        # html_content = response["messages"]
        st.write(str(response["messages"]))

        

# ————— Entry Point —————
if __name__ == "__main__":
    asyncio.run(build_and_run())