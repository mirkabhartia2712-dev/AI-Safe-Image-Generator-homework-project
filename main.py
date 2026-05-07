from io import BytesIO
import requests
import streamlit as st
from huggingface_hub import InferenceClient
import config
MODEL_ID = "stabilityai/stable-diffusion-3-medium-diffusers"
FILTER_API_URL = "https://filters-zeta.vercel.app/api/filter"
ENHANCE_SYS = (
    "Improve propmts for text-to-image. Return ONLY the enhanced prompt." 
    "Add subject, style, lighting, camera angle, backgound, colors. Keep it safe."
)
NEGATIVE = "low quality, blurry, distorted, watermark, text, cropped"
img_client = InferenceClient(provider="hf-inference",
                             api_key=config.HF_API_KEY)
def check_prompt_with_filter_api(prompt: str):
    try:
        response = requests.post(
            FILTER_API_URL,
            json={"prompt": prompt},
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            return {"ok": False, "reason": "Invalid filter API response."}
        
        return data
    
    except Exception as e:
        return{
            "ok": False,
            "reason": f"Filter API error: {str(e)}",
        }
    
def enhance_prompt(raw:str) -> str:
    from hf import generate_response
    out = generate_response(
        f"{ENHANCE_SYS}\nUser prompt: {raw}",
        temperatur=0.4,
        max_tokens=220,
    )
    return (out or raw).strip()

def gen_image(prompt: str):
    filter_result = check_prompt_with_filter_api(prompt)
    if not filter_result.get("ok"):
        return None, f"⚠️🫷🪅🤠 Prompt blocked by safetry filter.{filter_result.get('reason', 'unsafe prompt')}"
    
    try:
        return img_client.text_to_image(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            model=MODEL_ID,
        ), None
    
    except Exception as e:
        msg = str(e)
        if "negative_prompt" in msg or "unexpected keyword" in msg:
            try:
                return img_client.text_to_image(
                    prompt=prompt,
                    model=MODEL_ID,
                ), None
            except Exception as e2:
                msg = str(e2)
        if any(x in msg for x in ["402", "Payment Required", "pre-paid credits"]):
            return None, "❌🪅🤠 Image backend requires credits or model not available on hf-inference.\n\nRaw error: " + msg
        
        if "404" in msg or "Not FOund" in msg:
            return None, "❌🪅🤠 Model not served on this provider route (hf-inference).\n\nRaw error: " + msg
        
        return None, "Error during image generation: " + msg
    
    
def main():
    st.set_page_config(page_title="Safe AI Image Generator", layout="centered")
    st.title("📸🪅🤠 Safe AI Image Generator")
    st.info("Flow: Enter a prompt -> enhance it -> check it using the deployed safety API -> generate the image.")
    with st.form("image_form"):
        raw = st.text_area(                                          # fix: text_arena -> text_area
            "Image Description",
            height=120,
            placeholder="Example: A cozy cabin in snowy mountains at sunrise, cinematic lighting",
        )
        submit = st.form_submit_button("Generate Image")
    if submit:
        raw = raw.strip()
        if not raw:
            st.warning("❌🪅🤠 Please enter an image description")
        else:                                                         # ADD: everything below is new
            with st.spinner("Enhancing prompt..."):
                enhanced = enhance_prompt(raw)
            st.write(f"**Enhanced prompt:** {enhanced}")

            with st.spinner("Generating image..."):
                image, error = gen_image(enhanced)

            if error:
                st.error(error)
            else:
                st.image(image, caption="Generated Image")
                buf = BytesIO()
                image.save(buf, format="PNG")
                st.download_button("Download Image", buf.getvalue(), "image.png", "image/png")

if __name__ == "__main__":
    main()