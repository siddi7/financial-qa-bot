import os
import gradio as gr
from dotenv import load_dotenv
from src.financial_qa_bot import FinancialQABot

# Load environment variables
load_dotenv()

def create_gradio_interface():
    """Create Gradio interface for Financial QA Bot"""
    try:
        qa_bot = FinancialQABot()
    except Exception as e:
        raise RuntimeError(f"Failed to initialize QA Bot: {str(e)}")

    with gr.Blocks(title="Financial Statement Q&A Bot") as interface:
        document_namespace = gr.State()
        gr.Markdown("# Financial Statement Q&A Bot")
        gr.Markdown("""
        ### Upload your financial statement PDF and ask questions about the data
        Example questions:
        - What is the total revenue?
        - How much were the operating expenses?
        - What was the profit margin?
        - Show me the quarterly earnings
        """)

        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="Upload Financial Statement PDF",
                    file_types=[".pdf"]
                )
                process_button = gr.Button(
                    "Process Financial Statement",
                    variant="primary"
                )
                pdf_output = gr.Textbox(
                    label="PDF Processing Results",
                    lines=5,
                    interactive=False
                )

        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="Financial Q&A",
                    height=400
                )
                msg = gr.Textbox(
                    label="Ask a question about the financial data",
                    placeholder="e.g., What was the total revenue?"
                )
                clear = gr.Button("Clear Chat History")
            with gr.Column(scale=1):
                context_box = gr.Textbox(
                    label="Supporting Financial Data",
                    lines=10,
                    interactive=False
                )

        def process_pdf_handler(file):
            if file is None:
                return "Please upload a PDF file.", None
            summary, namespace = qa_bot.process_pdf(str(file))
            return summary, namespace

        def respond(message, chat_history, namespace):
            if not message.strip():
                return chat_history, "", ""

            answer, relevant_data = qa_bot.answer_question(message, namespace)
            history = (chat_history or []) + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": answer},
            ]
            return history, "", relevant_data

        def clear_chat():
            return [], ""

        # Wire up the interface
        process_button.click(
            process_pdf_handler,
            inputs=[file_input],
            outputs=[pdf_output, document_namespace]
        )

        msg.submit(
            respond,
            [msg, chatbot, document_namespace],
            [chatbot, msg, context_box]
        )

        clear.click(
            clear_chat,
            None,
            [chatbot, context_box]
        )

    return interface

if __name__ == "__main__":
    demo = create_gradio_interface()
    demo.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), share=False)
