import gradio as ui
import requests
import os
import pandas as pd
import json
import re
import subprocess
import base64
import matplotlib


matplotlib.use('Agg')
import matplotlib.pyplot as plt


KNOWLEDGE_DIR = "./assistant_knowledge"
IMAGE_DIR = "./assistant_plots"
os.makedirs(KNOWLEDGE_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

OLLAMA_API_URL = "http://127.0.0"


def learn_mode_handler(uploaded_file):
    if uploaded_file is None:
        return "No file selected."
    
    for f in os.listdir(KNOWLEDGE_DIR):
        os.remove(os.path.join(KNOWLEDGE_DIR, f))
    
    file_name = os.path.basename(uploaded_file.name)
    destination = os.path.join(KNOWLEDGE_DIR, file_name)
    
    with open(uploaded_file.name, "rb") as source, open(destination, "wb") as dest:
        dest.write(source.read())
        
    try:
        df = pd.read_csv(destination, sep=None, engine='python')
        df.columns = df.columns.str.strip()
        df.to_csv(destination, sep=';', index=False)
        
        return f"File '{file_name}' loaded.\nColumns found: {list(df.columns)}\nData preview:\n{df.to_string(index=False)}"
    except Exception as e:
        return f"Error reading file structure: {str(e)}"


def execute_generated_code(code_text):
    files = os.listdir(KNOWLEDGE_DIR)
    csv_files = [f for f in files if f.endswith('.csv')]
    if not csv_files:
        return None
    
    real_file_path = os.path.abspath(os.path.join(KNOWLEDGE_DIR, csv_files[0]))
    real_plot_path = os.path.abspath(os.path.join(IMAGE_DIR, "current_plot.png"))
    
    if os.path.exists(real_plot_path):
        os.remove(real_plot_path)

    try:
        df = pd.read_csv(real_file_path, sep=';')
        columns = [str(col).strip() for col in df.columns]
    except Exception as e:
        print(f"Error reading dataset columns: {str(e)}")
        return None

    clean_code = re.sub(r'FILE_PATH\s*=.*?\n', '', code_text)
    clean_code = re.sub(r'PLOT_PATH\s*=.*?\n', '', clean_code)

    for idx, col_name in enumerate(columns):
        pattern = r"df\[\s*['\"]" + re.escape(col_name) + r"['\"]\s*\]"
        clean_code = re.sub(pattern, f"df.iloc[:, {idx}]", clean_code)

        pattern_insensitive = r"df\[\s*['\"]" + re.escape(col_name.lower()) + r"['\"]\s*\]"
        clean_code = re.sub(pattern_insensitive, f"df.iloc[:, {idx}]", clean_code)

    runner_script = (
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        f"FILE_PATH = r'{real_file_path}'\n"
        f"PLOT_PATH = r'{real_plot_path}'\n\n"
        "# AI generated code:\n"
        f"{clean_code}\n"
    )
    
    script_path = "./runner.py"
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(runner_script)
        
    try:
        result = subprocess.run(["python3", script_path], capture_output=True, text=True, timeout=15)
        if result.returncode != 0:
            print(f"Code ERROR:\n{result.stderr}")
            
        if os.path.exists(real_plot_path):
            if os.path.exists(script_path):
                os.remove(script_path)
            return real_plot_path
    except Exception as e:
        print(f"ERROR: {str(e)}")
        
    if os.path.exists(script_path):
        os.remove(script_path)
    return None


def answer_mode_handler(user_message, chat_history):
    table_context = ""
    if os.path.exists(KNOWLEDGE_DIR):
        files = os.listdir(KNOWLEDGE_DIR)
        csv_files = [f for f in files if f.endswith('.csv')]
        if csv_files:
            file_path = os.path.join(KNOWLEDGE_DIR, csv_files[0])
            try:
                df = pd.read_csv(file_path, nrows=1, sep=';')
                table_context = (
                    f"Available local table file: '{csv_files}'.\n"
                    f"Use ONLY 'FILE_PATH' variable to load data via pd.read_csv(FILE_PATH, sep=';').\n"
                    f"Use ONLY 'PLOT_PATH' variable to save the final image via plt.savefig(PLOT_PATH, bbox_inches='tight').\n"
                    f"Exact column names in this dataset: {list(df.columns)}\n"
                )
            except:
                pass


    system_prompt = (
        "You are an expert local data analyst AI on an openSUSE server. Your task is to write Python code to visualize datasets.\n"
        f"{table_context}"
        "GENERATION RULES:\n"
        "1. Write all text responses, code, and labels strictly in English.\n"
        "2. The Python code block MUST be enclosed in triple backticks: ```python ... ```\n"
        "3. Use the exact column names from the provided metadata (case-sensitive).\n"
        "4. NEVER DEFINE FILE_PATH AND PLOT_PATH! They are provided in global environment."
        "5. In your code, load data using: df = pd.read_csv(FILE_PATH, sep=';')\n"
        "6. Always save the plot STRICTLY using: plt.savefig(PLOT_PATH, bbox_inches='tight'). Do not use plt.show().\n\n"
        "REFERENCE CODE EXAMPLE:\n"
        "```python\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n\n"
        "df = pd.read_csv(FILE_PATH, sep=';')\n"
        "plt.figure(figsize=(10, 6))\n"
        "plt.plot(df['Date'], df['Revenue'], color='red', marker='o')\n"
        "plt.grid(True)\n"
        "plt.savefig(PLOT_PATH, bbox_inches='tight')\n"
        "```"
    )

    ollama_messages = [{'role': 'system', 'content': system_prompt}]
    for msg in chat_history:
        ollama_messages.append({'role': msg['role'], 'content': str(msg['content'])})
    ollama_messages.append({'role': 'user', 'content': str(user_message)})

    chat_history.append({"role": "user", "content": user_message})
    chat_history.append({"role": "assistant", "content": ""})

    payload = {
        "model": "phi3.5",
        "messages": ollama_messages,
        "stream": True,
        "options": {"temperature": 0.0}
    }
    
    try:
        response = requests.post(OLLAMA_API_URL, json=payload, stream=True, verify=False)
        output_text = ""
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line.decode('utf-8'))
                if 'message' in chunk and 'content' in chunk['message']:
                    output_text += chunk['message']['content']
                    chat_history[-1]["content"] = output_text
                    yield "", chat_history
            
        code_blocks = re.findall(r"```python\s*(.*?)\s*```", output_text, re.DOTALL)
        if code_blocks:
            generated_code = code_blocks[0].strip()
            image_result = execute_generated_code(generated_code)
            
            if image_result and os.path.exists(image_result):
                with open(image_result, "rb") as img_file:
                    encoded_string = base64.b64encode(img_file.read()).decode("utf-8")
                markdown_image = f"\n\n![Plot](data:image/png;base64,{encoded_string})"
                chat_history[-1]["content"] = output_text + markdown_image
                yield "", chat_history

    except Exception as e:
        chat_history[-1]["content"] = f"Error: {str(e)}"
        yield "", chat_history

def custom_login(login, password):
    if login == "admin00" and password == "admin00":
        return ui.update(visible=False), ui.update(visible=True), ""
    return ui.update(visible=True), ui.update(visible=False), "Incorrect login or password!"

with ui.Blocks(title="AI Data Analyst") as demo: 
    with ui.Group(visible=True) as login_box:
        ui.Markdown("### Please enter your login and password to proceed.")
        user_input = ui.Textbox(label="Login", placeholder="Enter your login...")
        pass_input = ui.Textbox(label="Enter your password...", type="password", placeholder="Введите пароль")
        login_btn = ui.Button("Log in", variant="primary")
        error_msg = ui.Markdown(value="", elem_id="error-text")

    with ui.Group(visible=False) as main_app:
        ui.Markdown("### Project: Local AI Data Analyst (BASE: Microsoft Phi-3.5, OS: openSUSE Tumbleweed)")    
        with ui.Tabs():
            with ui.TabItem("Data Training (Upload CSV)"):
                file_input = ui.File(label="Select Table (.csv)", file_types=[".csv"])
                upload_button = ui.Button("Analyze Table Structure", variant="primary")
                status_output = ui.Textbox(label="Metadata for AI", interactive=False)
                upload_button.click(fn=learn_mode_handler, inputs=file_input, outputs=status_output)
                
            with ui.TabItem("Analysis & Plotting Chat"):
                chatbot = ui.Chatbot(label="Chat with Analyst")
                msg_input = ui.Textbox(label="Your Request (English)", placeholder="EXAMPLE: Plot a line chart showing Revenue by Date. Make the line red.")
                clear_btn = ui.ClearButton([msg_input, chatbot], value="Clear Chat")
                msg_input.submit(fn=answer_mode_handler, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])

    login_btn.click(fn=custom_login, inputs=[user_input, pass_input], outputs=[login_box, main_app, error_msg])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=ui.themes.Ocean())
