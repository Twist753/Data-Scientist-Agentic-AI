import streamlit as st
import pandas as pd
import os
import traceback
import json
from groq import Groq
from dotenv import load_dotenv
import importlib

# Load environment variables from .env file, if it exists
load_dotenv()

# --- Configuration & API Key Initialization ---
try:
    groq_api_key = os.environ["GROQ_API_KEY"]
    client = Groq(api_key=groq_api_key)
except KeyError:
    st.error("GROQ_API_KEY environment variable not set. Please set it to run the application.")
    client = None

# --- New Master Agent Definition ---

def master_agent(history, problem_details, data_preview, current_code):
    """
    A more advanced agent that decides whether to analyze data or write new code.
    It returns its decision and reasoning in a structured JSON format.
    """
    prompt = f"""
    You are an expert AI Data Scientist. Your goal is to achieve a target accuracy for a machine learning task.
    You must decide the next step: either analyze the data for more insights using a helper function, or modify the Python code to improve the model.

    **1. Project Details:**
    - Problem Type: {problem_details['problem_type']}
    - Target Type: {problem_details['target_type']}
    - Target Column(s): {problem_details['target_columns']}
    - Target Accuracy: > {problem_details['target_accuracy']}

    **2. Data Preview (Header and first 2 rows):**
    ```
    {data_preview}
    ```

    **3. History of Past Actions & Results:**
    This is a log of what you have tried so far and the results. Use it to inform your next decision.
    ```
    {history}
    ```

    **4. Available Helper Functions (for analysis):**
    - `helper.get_correlation_matrix(df, target_column)`: See feature correlations. Only works for single targets.
    - `helper.get_data_summary(df)`: Get a general overview of the data (types, stats).
    - `helper.get_missing_values(df)`: Check for missing data.

    **5. Current Code (`agent_code.py`):**
    This is the code that will be executed if you choose to modify it.
    ```python
    {current_code}
    ```

    **Your Task:**
    Decide the next action. Your response MUST be a single JSON object with NO PREAMBLE OR EXPLANATIONS.
    The JSON object must have three keys:
    1.  "decision": Either "USE_HELPER" or "MODIFY_CODE".
    2.  "explanation": A short, user-facing sentence explaining your choice.
    3.  "action_details":
        - If "USE_HELPER", provide the exact, runnable Python function call.
        - If "MODIFY_CODE", provide the complete, new, runnable Python script.

    **VERY IMPORTANT JSON RULE**: For "MODIFY_CODE", the entire Python script must be a single, valid JSON string. All newlines must be escaped as \\n, and all indentation MUST be preserved.
    Example: "def my_func():\\n    print('hello world')"

    **Rules for Modifying Code:**
    - The function signature MUST be `def run_pipeline(df, target_column):`.
    - It MUST return a dictionary with at least an 'accuracy' key. Example: {{'accuracy': 0.88}}.
    - It MUST use the `df` argument directly. DO NOT read files from disk.
    - To avoid `DataConversionWarning`, ensure your target variable `y` is a 1D array. If you create `y` using `df[[target_column]]`, convert it using `y = y.values.ravel()` before fitting any model or encoder.
    - **Performance Tip 1**: For hyperparameter tuning, prefer `RandomizedSearchCV` over `GridSearchCV` as it is much faster.
    - **Performance Tip 2**: If the dataframe has more than 10,000 rows, consider training on a smaller sample (e.g., `df.sample(n=10000)`) for initial iterations to speed up tuning.
    - Use valid, common scikit-learn imports.

    **Advice for Modifying Code:**
    Always follow a progressive complexity approach. Start simple and only increase complexity if simpler methods do not improve results:
    1. Start with simple data cleaning (handling nulls, duplicates, outliers) and run a simple baseline model (Linear/Logistic Regression or basic Decision Tree).
    2. Improve preprocessing (scaling, encoding, feature selection, feature engineering) and retry.
    3. Try stronger models such as Random Forest or Gradient Boosting.
    4. If needed, move to advanced models like XGBoost, CatBoost, or LightGBM.
    5. Explore simple Neural Networks (MLP preferred) if boosting methods plateau.
    6. Use ensembles (stacking, blending, bagging) starting with simple averaging.
    7. Apply advanced preprocessing (dimensionality reduction, feature interactions) and meta-learners.
    8. Use post-processing tricks (quantile clipping, residual correction, calibration).
    9. Tune hyperparameters (prefer light/randomized search before full grid search).
    10. If all else fails, explore fundamentally different approaches (RNNs, Transformers, AutoML).
    Key principle: Always escalate gradually. Solve problems with the simplest possible code before moving to advanced or computationally expensive solutions.

    Now, provide your decision as a single JSON object.
    """
    return get_llm_response(prompt, "llama-3.3-70b-versatile")


def get_llm_response(prompt, model):
    """Generic function to get a response from the LLM."""
    if not client: return "Error: Groq client not initialized."
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=model,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return json.dumps({"decision": "ERROR", "explanation": f"API Error: {e}", "action_details": ""})


# --- Main Application Logic ---

def execute_agent_code(df, target_columns):
    """Executes the code in agent_code.py and returns the results."""
    try:
        local_scope = {'pd': pd, 'df': df.copy(), 'target_column': target_columns}
        with open("agent_code.py", "r") as f: code = f.read()
        exec(code, local_scope)
        metrics = local_scope['run_pipeline'](df.copy(), target_columns)
        return metrics, None
    except Exception:
        return None, traceback.format_exc()

# --- Streamlit UI ---

st.set_page_config(layout="wide")
st.title("🤖 Agentic AI Data Scientist v2.3")

if 'df' not in st.session_state:
    st.session_state.df = None

if not client:
    st.warning("Please configure your GROQ API Key to proceed.")
else:
    with st.sidebar:
        st.header("1. Project Configuration")
        uploaded_file = st.file_uploader("Upload your dataset (CSV)", type="csv")

        if uploaded_file is not None:
            st.session_state.df = pd.read_csv(uploaded_file)

        target_columns = []
        problem_type = "Classification"
        target_type = "Single-label"

        if st.session_state.df is not None:
            df = st.session_state.df
            st.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
            
            problem_type = st.selectbox("Select Problem Type", ["Classification", "Regression"])

            if problem_type == "Classification":
                target_type = st.radio("Select Target Type", ["Single-label", "Multi-label"], key="class_target")
            elif problem_type == "Regression":
                target_type = st.radio("Select Target Type", ["Single-target", "Multi-target"], key="reg_target")

            if "Single" in target_type:
                options = [""] + list(df.columns)
                selected_col = st.selectbox("Select Target Column", options)
                if selected_col:
                    target_columns = [selected_col]
            else:
                target_columns = st.multiselect("Select Target Columns", df.columns)
        
        st.header("2. Goal & Constraints")
        target_accuracy = st.slider("Target Accuracy Score", 0.1, 1.0, 0.8, 0.01)
        max_iterations = st.number_input("Maximum Code Iterations", 2, 10, 5)
        
        is_disabled = (st.session_state.df is None or not target_columns)
        start_button = st.button("Start AI Analysis", disabled=is_disabled)

    if start_button:
        st.header("🚀 Analysis in Progress...")
        status_area = st.empty()
        history = "No actions taken yet."
        
        with open("agent_code.py", "r") as f:
            current_code = f.read()

        problem_details = {
            'problem_type': problem_type, 'target_type': target_type,
            'target_columns': target_columns, 'target_accuracy': target_accuracy
        }
        data_preview = st.session_state.df.head(2).to_string()
        
        coding_iterations = 0
        eval_metrics = {}

        while coding_iterations < max_iterations:
            status_area.info(f"**Looping... Code Iteration {coding_iterations + 1} of {max_iterations} in progress.**")

            agent_response_str = master_agent(history, problem_details, data_preview, current_code)
            
            try:
                # --- ROBUST JSON PARSING ---
                start_index = agent_response_str.find('{')
                end_index = agent_response_str.rfind('}') + 1
                if start_index != -1 and end_index != 0:
                    clean_json_str = agent_response_str[start_index:end_index]
                    agent_response = json.loads(clean_json_str)
                else:
                    raise json.JSONDecodeError("No valid JSON object found.", agent_response_str, 0)
                # --- END OF FIX ---

                decision = agent_response.get("decision", "ERROR")
                explanation = agent_response.get("explanation", "No explanation provided.")
                action_details = agent_response.get("action_details", "")
            except json.JSONDecodeError:
                decision = "ERROR"
                explanation = "Agent returned an invalid JSON response."
                action_details = agent_response_str

            if decision == "USE_HELPER":
                st.info(f"**Step: Analysis** - {explanation}")
                try:
                    import helper
                    importlib.reload(helper)
                    eval_context = {"helper": helper, "df": st.session_state.df, "target_column": target_columns}
                    analysis_result = eval(action_details, eval_context)
                    history += f"\n- Action: Used helper '{action_details}'.\n- Result: {analysis_result}"
                except Exception as e:
                    history += f"\n- Action: Used helper '{action_details}'.\n- Result: Error - {e}"
                continue

            elif decision == "MODIFY_CODE":
                coding_iterations += 1
                st.info(f"**Step: Code Modification (Iteration {coding_iterations})** - {explanation}")
                
                current_code = action_details
                with open("agent_code.py", "w") as f:
                    f.write(current_code)

                with st.spinner("Executing new script to evaluate performance..."):
                    eval_metrics, error = execute_agent_code(st.session_state.df, target_columns)

                st.subheader(f"Results for Iteration {coding_iterations}")
                if error:
                    st.error(f"An error occurred during execution:\n{error}")
                    history += f"\n- Action: Modified code.\n- Result: Execution Error - {error}"
                else:
                    st.metric("Accuracy", f"{eval_metrics.get('accuracy', 0.0):.4f}")
                    st.json(eval_metrics)
                    history += f"\n- Action: Modified code.\n- Result: {eval_metrics}"
                    with st.expander("View Code for this Iteration"):
                        st.code(current_code, language='python')
                    
                    if eval_metrics.get('accuracy', 0.0) > target_accuracy:
                        st.success(f"🎯 Target accuracy of {target_accuracy} reached!")
                        st.balloons()
                        break
            
            else:
                st.error(f"Agent decision error: {explanation}")
                st.code(action_details)
                break
        
        status_area.success("Analysis complete.")
        final_accuracy = eval_metrics.get('accuracy', 0.0) if eval_metrics else 0.0
        if coding_iterations >= max_iterations and final_accuracy < target_accuracy:
            st.warning("Maximum iterations reached. The target accuracy was not achieved.")

