import torch
from diffusers import Flux2KleinPipeline
from PIL import Image
from steering import load_steering_vector
from models.flux2._utils import encode_flux2_klein_prompt_embeds, MAX_SEQUENCE_LENGTH
from diffusers.pipelines.flux2.system_messages import SYSTEM_MESSAGE, SYSTEM_MESSAGE_UPSAMPLING_I2I, SYSTEM_MESSAGE_UPSAMPLING_T2I

device = "cuda"
dtype = torch.bfloat16

pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=dtype)
pipe.enable_model_cpu_offload()  # save some VRAM by offloading the model to CPU

text_encoder = pipe.text_encoder
tokenizer = pipe.tokenizer

prompt = "without changing the layout of the scene and background, make the scene as a cyberpunk"

base_prompt_embeds, input_ids = encode_flux2_klein_prompt_embeds(
    text_encoder=text_encoder, tokenizer=tokenizer, prompt=prompt, device=device,
    max_sequence_length=MAX_SEQUENCE_LENGTH, system_message=SYSTEM_MESSAGE,
    hidden_states_layers=(9,18,27),
)

# steering_vector = load_steering_vector("outputs/cyberpunk/steering_last_layer.npy",device="cuda")


prompt_embeds = base_prompt_embeds.clone()

hidden_dim = prompt_embeds.shape[-1]

def create_rotation_matrix(dim, angle_rad):
    R = torch.eye(dim)
    cos_a = torch.cos(torch.tensor(angle_rad))
    sin_a = torch.sin(torch.tensor(angle_rad))
    
    # Rotate 2D pairs independently across the high-dimensional space
    for i in range(0, dim - 1, 2):
        R[i, i] = cos_a
        R[i, i+1] = -sin_a
        R[i+1, i] = sin_a
        R[i+1, i+1] = cos_a
    return R

# 4. Rotate the embedding by 45 degrees (pi/4 radians)

print(f"prompt embeds shape = {prompt_embeds.shape}")

# print(f"input_ids = {input_ids[0,:80]}")

# decoded = tokenizer.decode(input_ids[0,:80])
# for i in range (0):
#     decode = tokenizer.decode(input_ids[0,i])
#     print(f"Token {i}: {decode}")  # decode the tokens for "vintage" and "car"

  # zero out the tokens for "vintage" and "car"  

img = Image.open("models/flux2/vintage_car2.png").convert("RGB")

for i in range (0,8):
    for j in [51,52]:
        # prompt_embeds[0,j,:] += i*torch.randn_like(prompt_embeds[0,j,:],dtype=torch.bfloat16)
        angle = i*(torch.pi / 4)
        R = create_rotation_matrix(hidden_dim, angle)
        R = R.to(device = "cuda")
        R = R.to(dtype=torch.bfloat16)
        prompt_embeds= prompt_embeds.to(device = "cuda")
        print(f"R device = {R.device}")
        print(f"prompt device = {prompt_embeds.device}")
        prompt_embeds[0,j,:] = torch.matmul(prompt_embeds[0,j,:],R)
    image = pipe(
        image = img,
        prompt=None,
        prompt_embeds = prompt_embeds,
        height=1024,
        width=1024,
        guidance_scale=1.0,
        num_inference_steps=4,
        generator=torch.Generator(device=device).manual_seed(0)
    ).images[0]
    image.save(f"test_{i}.png")


# import torch
# import torch.nn as np
# from transformers import AutoModelForCausalLM, AutoTokenizer

# # 1. Load model and tokenizer (using a small model for testing)
# model_name = "gpt2"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(model_name)
# model.eval()

# # 2. Extract the embedding of your target word
# target_word = "cat"
# input_ids = tokenizer.encode(target_word, return_tensors="pt")
# with torch.no_grad():
#     # Get the raw embedding vector
#     embeddings = model.transformer.wte(input_ids)  # Shape: [1, 1, hidden_dim]

# hidden_dim = embeddings.shape[-1]

# # 3. Create a block-diagonal 2D rotation matrix
# def create_rotation_matrix(dim, angle_rad):
#     R = torch.eye(dim)
#     cos_a = torch.cos(torch.tensor(angle_rad))
#     sin_a = torch.sin(torch.tensor(angle_rad))
    
#     # Rotate 2D pairs independently across the high-dimensional space
#     for i in range(0, dim - 1, 2):
#         R[i, i] = cos_a
#         R[i, i+1] = -sin_a
#         R[i+1, i] = sin_a
#         R[i+1, i+1] = cos_a
#     return R

# # 4. Rotate the embedding by 45 degrees (pi/4 radians)
# angle = torch.pi / 4 
# R = create_rotation_matrix(hidden_dim, angle)

# # Apply rotation: multiply the embedding vector by the rotation matrix
# rotated_embeddings = torch.matmul(embeddings, R)

# # 5. Pass both vectors to the LM Head to decode into word probabilities
# with torch.no_grad():
#     original_logits = model.lm_head(embeddings).squeeze()
#     rotated_logits = model.lm_head(rotated_embeddings).squeeze()

# # 6. Print and compare top 5 predicted tokens
# def print_top_tokens(logits, label):
#     probs = torch.softmax(logits, dim=-1)
#     top_k = torch.topk(probs, 5)
#     print(f"\n--- Top predictions for {label} ---")
#     for i in range(5):
#         token = tokenizer.decode([top_k.indices[i].item()])
#         print(f"{token.strip()}: {top_k.values[i].item():.4f}")

# print_top_tokens(original_logits, f"Original '{target_word}'")
# print_top_tokens(rotated_logits, f"Rotated '{target_word}' ({int(angle*180/torch.pi)} degrees)")
