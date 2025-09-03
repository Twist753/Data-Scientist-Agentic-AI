# Agentic AI Data Scientist

An autonomous AI system that iteratively writes, debugs, and refines machine learning code to solve user-defined data science problems.

## Overview
This project is an agentic AI system designed to automate the machine learning workflow. A user provides a dataset and defines a performance target (e.g., accuracy). The agent then autonomously analyzes the data, generates ML pipeline code, evaluates its performance, and iteratively debugs and refines the code to meet the specified goal.

The system employs a dual-agent architecture: a **Master Agent** for strategic planning and code generation, and a **Fixer Agent** for automated debugging, creating a robust, self-correcting loop.

## Core Features
- **Streamlit UI**: Interactive web interface for dataset upload and project configuration.  
- **Autonomous Operation**: Operates independently to achieve a user-defined performance metric.  
- **Dual-Agent Architecture**:  
  - **Master Agent**: Handles high-level strategy, data analysis, and ML code generation.  
  - **Fixer Agent**: Specialized agent for debugging code that fails during execution.  
- **Iterative Refinement**: Continuously improves generated code based on performance feedback.  
- **Automated EDA**: The Master Agent employs helper functions for exploratory data analysis.

## System Workflow
The system operates on a continuous loop of decision-making, execution, and evaluation:

1. **Configuration**: User uploads a dataset and defines ML problem parameters and performance target via Streamlit.  
2. **Decision**: The Master Agent evaluates historical performance and decides whether to conduct further data analysis or modify ML code.  
3. **Execution**: The orchestrator executes the generated code in a controlled environment.  
4. **Evaluation & Correction**:  
   - **On Success**: Performance is measured against the target. If met, the process concludes.  
   - **On Failure**: Execution errors trigger the Fixer Agent, which debugs the code and submits a corrected version.  
5. **Iteration**: The loop repeats until the goal is achieved or the maximum iteration limit is reached.

## Project Structure
```
.
├── agent_code.py         # Dynamically generated ML pipeline code
├── agents.py             # Prompts for the Master and Fixer agents
├── helper.py             # Helper functions for automated EDA
├── main.py               # Streamlit application and orchestrator
├── README.md             # Project documentation
├── requirements.txt      # Project dependencies
└── test_dataset/         # Directory for sample datasets
```

## Local Setup and Installation

### Prerequisites
- Python 3.8+

### Installation
Clone the repository:
```bash
git clone https://github.com/your-username/agentic-ai-data-scientist.git
cd agentic-ai-data-scientist
```

Create and activate a virtual environment:

**For Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**For macOS/Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Configure API key:  
Create a `.env` file in the project root and add your Groq API key:
```
GROQ_API_KEY="YOUR_GROQ_API_KEY"
```

## Running the Application
Launch the Streamlit application:
```bash
streamlit run main.py
```
The application will open in a new browser tab.

## Application Usage
1. **Upload Data**: Upload a CSV dataset using the file browser.  
2. **Configure Problem**: Specify the problem type (Classification/Regression), target type, and target column(s).  
3. **Set Goal**: Define the target accuracy score and maximum number of iterations.  
4. **Start Analysis**: Initiate the agentic workflow.  
5. **Monitor Progress**: Observe the agent’s decisions, code modifications, and performance results in real time.  

## Contributing
Contributions are welcome. Please open an issue to discuss proposed changes or submit a pull request.

## License
This project is licensed under the [MIT License](LICENSE).
