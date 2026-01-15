#!/usr/bin/env python3
# streamlit_app.py

import streamlit as st
import os
import asyncio
import json
import base64
from typing import Optional, List, Dict
import requests
from serpapi import GoogleSearch
from io import BytesIO
from PIL import Image as PILImage

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient


# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(to bottom right, #EEF2FF, #FAF5FF, #FDF2F8);
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
    }
    .agent-card {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid;
    }
    .researcher {
        background-color: #DBEAFE;
        border-color: #3B82F6;
    }
    .writer {
        background-color: #E9D5FF;
        border-color: #A855F7;
    }
    .editor {
        background-color: #D1FAE5;
        border-color: #10B981;
    }
    .image-gen {
        background-color: #FED7AA;
        border-color: #F97316;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------
# Tool Functions
# -------------------------
def serpapi_search_tool(query: str) -> str:
    """
    Fetch top 5 Google Search results via SerpAPI and return summarized findings in JSON.
    """
    serp_key = os.environ.get("SERPAPI_API_KEY")
    if not serp_key:
        return json.dumps({"error": "SERPAPI_API_KEY not set"}, indent=2)

    try:
        params = {
            "engine": "google",
            "q": query,
            "api_key": serp_key,
            "num": 5
        }

        search = GoogleSearch(params)
        results = search.get_dict()

        findings = []
        if "organic_results" in results:
            for item in results["organic_results"][:5]:
                title = item.get("title", "No title")
                snippet = item.get("snippet", "No snippet")
                link = item.get("link", "")
                findings.append({
                    "title": title,
                    "snippet": snippet,
                    "url": link
                })

        return json.dumps({
            "query": query,
            "findings_count": len(findings),
            "findings": findings
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)}, indent=2)


def hf_image_generator(
    prompt: str,
    model: str = "stabilityai/stable-diffusion-xl-base-1.0",
    output_dir: str = "images",
    timeout: int = 120,
) -> str:
    """
    Generate an image using Hugging Face API and save it.
    """
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY")
    if not hf_token:
        raise RuntimeError("HF_TOKEN or HUGGINGFACE_API_KEY environment variable not set.")

    endpoint = f"https://router.huggingface.co/hf-inference/models/{model}"
    accepts = ["image/png", "image/jpeg", "application/octet-stream"]
    payload = {"inputs": prompt}

    os.makedirs(output_dir, exist_ok=True)

    def _safe_name(s: str) -> str:
        return "".join(c for c in s if c.isalnum() or c in (" ", "-", "_")).strip()[:60].replace(" ", "_") or "image"

    model_safe = model.replace("/", "_").replace(":", "_")
    prompt_safe = _safe_name(prompt)
    filename_base = os.path.join(output_dir, f"hf_{model_safe}_{prompt_safe}.png")
    filename = filename_base
    counter = 1
    while os.path.exists(filename):
        filename = os.path.join(output_dir, f"hf_{model_safe}_{prompt_safe}_{counter}.png")
        counter += 1

    last_error = None

    for accept in accepts:
        headers = {
            "Authorization": f"Bearer {hf_token}",
            "Accept": accept,
        }
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, stream=True, timeout=timeout)
        except requests.RequestException as e:
            last_error = f"Request error with Accept={accept}: {e}"
            continue

        if resp.status_code != 200:
            try:
                err = resp.json()
                last_error = f"HF API error (status {resp.status_code}): {err.get('error') or err}"
            except Exception:
                last_error = f"HF API error (status {resp.status_code}): {resp.text[:500]}"
            continue

        content_type = resp.headers.get("Content-Type", "")
        if "image/" in content_type or "application/octet-stream" in content_type:
            try:
                with open(filename, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                return filename
            except Exception as e:
                if os.path.exists(filename):
                    os.remove(filename)
                raise RuntimeError(f"Failed to save image: {e}")

        try:
            js = resp.json()
            def _find_b64(obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, str) and len(v) > 200 and any(ch in v for ch in "+/="):
                            return v
                        res = _find_b64(v)
                        if res:
                            return res
                elif isinstance(obj, list):
                    for item in obj:
                        res = _find_b64(item)
                        if res:
                            return res
                return None

            b64 = _find_b64(js)
            if b64:
                try:
                    img_bytes = base64.b64decode(b64)
                    with open(filename, "wb") as f:
                        f.write(img_bytes)
                    return filename
                except Exception as e:
                    last_error = f"Failed to decode base64: {e}"
        except Exception:
            pass

    raise RuntimeError(f"Image generation failed. Last error: {last_error}")


def _image_tool(prompt: str) -> str:
    """Wrapper for image generation tool."""
    return hf_image_generator(prompt, output_dir=os.path.join(os.path.dirname(__file__), "images"))


# -------------------------
# Agent System
# -------------------------
class MessageCollector:
    """Collects messages from agents for display."""
    def __init__(self):
        self.messages: List[Dict] = []
    
    def add_message(self, agent: str, content: str):
        self.messages.append({
            "agent": agent,
            "content": content
        })


async def run_agent_system(
    query: str,
    want_image: bool = False,
    image_prompt: Optional[str] = None,
    api_key: str = None,
    message_collector: MessageCollector = None
):
    """Run the multi-agent system."""
    
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini",
        api_key=api_key,
        model_info={
            "vision": True,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": True,
        },
    )

    # Create agents
    researcher = AssistantAgent(
        "ResearcherAgent",
        description="Finds factual information using SerpAPI and summarizes them as JSON findings.",
        model_client=model_client,
        tools=[serpapi_search_tool],
        system_message="""
You are ResearcherAgent. Use the serpapi_search_tool to collect top 5 factual, up-to-date web results.
Each result includes a title, snippet, and URL. Combine and summarize the data into a structured JSON output.

Output strictly in this format:
FINDINGS_JSON:
{
  "query": "...",
  "findings_count": ...,
  "findings": [
    {"title": "...", "snippet": "...", "url": "..."},
    ...
  ]
}
"""
    )

    writer = AssistantAgent(
        "WriterAgent",
        description="Writes a short article based on the research findings.",
        model_client=model_client,
        system_message="""
You are WriterAgent. Use the FINDINGS from ResearcherAgent to write a short, friendly, 150-200 word article.
Tone: informative and positive. Do not add new facts that aren't in the findings.
If an image has been generated and its caption/path is provided, mention the image briefly in one sentence.
End with a clear closing sentence.
"""
    )

    editor = AssistantAgent(
        "EditorAgent",
        description="Edits the article for grammar and clarity.",
        model_client=model_client,
        system_message="""
You are EditorAgent. Review the article from WriterAgent. Fix grammar and flow, ensure clarity and coherence.
If there are factual items that lack explicit citation, mark them with [VERIFY].
End your message with 'TERMINATE' when the article is ready.
"""
    )

    image_agent = AssistantAgent(
        "ImageGeneratorAgent",
        description="Generates an image using the Hugging Face Inference API.",
        model_client=model_client,
        tools=[_image_tool],
        system_message="""
You are ImageGeneratorAgent. When given IMAGE_PROMPT in the conversation, call the provided image tool to generate an image.
Return a single line exactly in the format:

IMAGE_CREATED: <filepath>

If generation fails, return a single line:

IMAGE_FAILED: <reason>
"""
    )

    termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(max_messages=30)
    selector_prompt = """Select one agent to act next.

{roles}

Conversation history:
{history}

Available participants: {participants}
Typical order: ResearcherAgent → WriterAgent → EditorAgent. If IMAGE_REQUESTED is yes, ImageGeneratorAgent may be used to produce an image before the WriterAgent drafts.
Only one agent should speak per turn.
"""

    team = SelectorGroupChat(
        [researcher, writer, editor, image_agent],
        model_client=model_client,
        termination_condition=termination,
        selector_prompt=selector_prompt,
    )

    # Build task
    image_section = ""
    if want_image:
        prompt_text = image_prompt.strip() if image_prompt else f"A friendly illustrative image for: {query}"
        image_section = f"\nIMAGE_REQUESTED: yes\nIMAGE_PROMPT: {prompt_text}\n"
    else:
        image_section = "\nIMAGE_REQUESTED: no\n"

    task = (
        f"User query: {query}\n\n"
        f"{image_section}"
        "Start with ResearcherAgent finding facts. Then WriterAgent should write a short article from FINDINGS. "
        "Then EditorAgent should edit. If IMAGE_REQUESTED is yes, the selector may call "
        "ImageGeneratorAgent to produce an image and output IMAGE_CREATED: <filepath> before WriterAgent writes the draft."
    )

    # Run and collect messages
    result_messages = []
    generated_image_path = None
    
    async for message in team.run_stream(task=task):
        if hasattr(message, 'source') and hasattr(message, 'content'):
            agent_name = message.source
            content = message.content if isinstance(message.content, str) else str(message.content)
            
            if message_collector:
                message_collector.add_message(agent_name, content)
            
            result_messages.append({"agent": agent_name, "content": content})
            
            # Check for image generation
            if "IMAGE_CREATED:" in content:
                image_path = content.split("IMAGE_CREATED:")[1].strip().split()[0]
                # Store in session state immediately
                st.session_state['current_image_path'] = image_path
                if os.path.exists(image_path):
                    generated_image_path = image_path

    return result_messages, generated_image_path


# -------------------------
# Streamlit UI
# -------------------------
def main():
    # Header
    st.markdown("""
    <div style='text-align: center; padding: 2rem 0;'>
        <h1 style='color: #4F46E5; font-size: 3rem; margin-bottom: 0.5rem;'>
            🤖 Multi-Agent Research System
        </h1>
        <p style='color: #6B7280; font-size: 1.2rem;'>
            Collaborative AI agents for research, writing, and image generation
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Keys
        st.subheader("API Keys")
        openai_key = st.text_input("OpenAI API Key", type="password", value=os.environ.get("OPENAI_API_KEY", ""))
        serpapi_key = st.text_input("SerpAPI Key", type="password", value=os.environ.get("SERPAPI_API_KEY", ""))
        hf_key = st.text_input("Hugging Face API Key", type="password", value=os.environ.get("HUGGINGFACE_API_KEY", ""))
        
        # Set environment variables
        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key
        if serpapi_key:
            os.environ["SERPAPI_API_KEY"] = serpapi_key
        if hf_key:
            os.environ["HUGGINGFACE_API_KEY"] = hf_key
        
        st.divider()
        
        # Agent Info
        st.subheader("🤖 Active Agents")
        st.markdown("""
        - 🔍 **ResearcherAgent**: Finds information
        - ✍️ **WriterAgent**: Crafts articles
        - 📝 **EditorAgent**: Polishes content
        - 🎨 **ImageGeneratorAgent**: Creates visuals
        """)

    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Research Query")
        query = st.text_area(
            "Enter your research topic or question:",
            placeholder="e.g., Latest developments in renewable energy",
            height=100
        )
    
    with col2:
        st.subheader("🎨 Image Generation")
        want_image = st.checkbox("Generate illustrative image", value=False)
        image_prompt = st.text_input(
            "Custom image prompt (optional):",
            placeholder="Leave blank to use research topic",
            disabled=not want_image
        )

    # Run button
    if st.button("🚀 Start Research", type="primary", use_container_width=True):
        if not query.strip():
            st.error("Please enter a research query.")
            return
        
        if not openai_key:
            st.error("Please provide your OpenAI API Key in the sidebar.")
            return
        
        if not serpapi_key:
            st.warning("SerpAPI key not provided. Research functionality may be limited.")
        
        if want_image and not hf_key:
            st.warning("Hugging Face API key not provided. Image generation will be skipped.")
        
        # Initialize session state
        if 'messages' not in st.session_state:
            st.session_state.messages = []
        if 'image_path' not in st.session_state:
            st.session_state.image_path = None
        
        # Create tabs
        tab1, tab2, tab3 = st.tabs(["💬 Agent Conversation", "🎨 Generated Image", "📄 Final Article"])
        
        with tab1:
            conversation_container = st.container()
        
        with tab2:
            image_container = st.container()
        
        with tab3:
            article_container = st.container()
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Run the agent system
        try:
            status_text.text("🔄 Initializing agents...")
            progress_bar.progress(10)
            
            collector = MessageCollector()
            
            # Run async function
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            messages, image_path = loop.run_until_complete(
                run_agent_system(
                    query=query,
                    want_image=want_image,
                    image_prompt=image_prompt,
                    api_key=openai_key,
                    message_collector=collector
                )
            )
            loop.close()
            
            progress_bar.progress(100)
            status_text.text("✅ Complete!")
            
            st.session_state.messages = messages
            st.session_state.image_path = image_path
            
            # Also check session state for image path
            if 'current_image_path' in st.session_state and not image_path:
                image_path = st.session_state['current_image_path']
            
            # Display conversation
            with conversation_container:
                st.subheader("Agent Conversation")
                for msg in messages:
                    agent = msg['agent']
                    content = msg['content']
                    
                    # Determine agent style
                    if 'Researcher' in agent:
                        css_class = "researcher"
                        icon = "🔍"
                    elif 'Writer' in agent:
                        css_class = "writer"
                        icon = "✍️"
                    elif 'Editor' in agent:
                        css_class = "editor"
                        icon = "📝"
                    elif 'Image' in agent:
                        css_class = "image-gen"
                        icon = "🎨"
                    else:
                        css_class = "researcher"
                        icon = "🤖"
                    
                    st.markdown(f"""
                    <div class='agent-card {css_class}'>
                        <strong>{icon} {agent}</strong><br>
                        <div style='margin-top: 0.5rem; white-space: pre-wrap;'>{content}</div>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Display image
            with image_container:
                # Look for image path in messages
                found_image = image_path
                if not found_image:
                    for msg in messages:
                        if "IMAGE_CREATED:" in msg['content']:
                            path = msg['content'].split("IMAGE_CREATED:")[1].strip().split()[0]
                            if os.path.exists(path):
                                found_image = path
                                break
                
                if found_image and os.path.exists(found_image):
                    st.subheader("🎨 Generated Image")
                    
                    # Display the image
                    try:
                        img = PILImage.open(found_image)
                        st.image(img, use_container_width=True, caption="AI Generated Illustration")
                        st.success(f"✅ Image saved at: {found_image}")
                        
                        # Download button
                        with open(found_image, "rb") as f:
                            st.download_button(
                                label="📥 Download Image",
                                data=f,
                                file_name=os.path.basename(found_image),
                                mime="image/png",
                                use_container_width=True
                            )
                    except Exception as e:
                        st.error(f"Error loading image: {str(e)}")
                        st.info(f"Image path: {found_image}")
                else:
                    st.info("No image was generated for this query.")
                    if want_image:
                        st.warning("Image generation was requested but no image file was found. Check the conversation tab for details.")
            
            # Display final article
            with article_container:
                st.subheader("📄 Final Article")
                
                # Find the editor's final message
                final_article = None
                for msg in reversed(messages):
                    if 'Editor' in msg['agent']:
                        final_article = msg['content']
                        break
                
                if final_article:
                    # Clean up the article text
                    article_text = final_article.replace("TERMINATE", "").strip()
                    st.markdown(f"""
                    <div style='background: white; padding: 2rem; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);'>
                        <div style='line-height: 1.8; font-size: 1.1rem; color: #374151;'>
                            {article_text.replace(chr(10), '<br><br>')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Look for image in messages or from image_path
                    found_image = image_path
                    if not found_image:
                        for msg in messages:
                            if "IMAGE_CREATED:" in msg['content']:
                                path = msg['content'].split("IMAGE_CREATED:")[1].strip().split()[0]
                                if os.path.exists(path):
                                    found_image = path
                                    break
                    
                    if found_image and os.path.exists(found_image):
                        st.divider()
                        st.subheader("Article Illustration")
                        try:
                            img = PILImage.open(found_image)
                            st.image(img, caption="AI Generated Illustration", use_container_width=True)
                        except Exception as e:
                            st.error(f"Error loading image: {str(e)}")
                else:
                    st.warning("No final article found.")
        
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            st.exception(e)
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #6B7280; padding: 1rem;'>
        <p>💡 <strong>How it works:</strong> ResearcherAgent finds information → 
        ImageGeneratorAgent creates visuals (optional) → 
        WriterAgent crafts the article → 
        EditorAgent polishes the final output</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()