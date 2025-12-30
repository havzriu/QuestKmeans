import torch
import math
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.cluster import KMeans

# --- 1. 准备模型 ---
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading {MODEL_ID} on {device}...")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16 if device=="cuda" else torch.float32).to(device)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# --- 2. 构造“大海捞针”数据 ---
def create_haystack_data():
    noise_text = "The sky is blue and the grass is green. " * 30 
    needle_text = " !!! The secret passkey is 85721 !!! " 
    full_text = noise_text + needle_text + noise_text
    query_text = "What is the secret passkey?"
    return full_text, query_text, needle_text

# --- 3. 核心算法对比 (已修复维度问题) ---

def calculate_page_scores(Q_query, K_full, page_size=16, method="Quest"):
    seq_len = K_full.shape[0]
    num_pages = math.ceil(seq_len / page_size)
    
    pad_len = num_pages * page_size - seq_len
    if pad_len > 0:
        K_padded = torch.cat([K_full, torch.zeros(pad_len, K_full.shape[1], device=device)], dim=0)
    else:
        K_padded = K_full
        
    K_pages = K_padded.view(num_pages, page_size, -1) 
    
    page_scores = []
    
    # [Fix] 使用 Query 的最后一个 token 向量，并确保它是 1D 数组
    Q_vec = Q_query[-1, :] # [dim]
    
    # 转 numpy
    K_pages_np = K_pages.float().cpu().numpy()
    Q_vec_np = Q_vec.float().cpu().numpy() # shape: (dim,)
    
    for i in range(num_pages):
        page_data = K_pages_np[i] # shape: (16, dim)
        
        if method == "Quest":
            # Max Pooling
            repr_vector = np.max(page_data, axis=0) # shape: (dim,)
            # (dim,) dot (dim,) -> Scalar
            score = np.dot(Q_vec_np, repr_vector)
            
        elif method == "Quest-K":
            # Clustering (K=2)
            try:
                # 显式指定 n_clusters=2
                kmeans = KMeans(n_clusters=2, n_init=3, max_iter=10, random_state=42) 
                kmeans.fit(page_data)
                centroids = kmeans.cluster_centers_ # (2, dim)
                
                # (2, dim) dot (dim,) -> (2,)
                scores = np.dot(centroids, Q_vec_np)
                score = np.max(scores)
            except:
                # 回退方案
                score = np.dot(Q_vec_np, np.mean(page_data, axis=0))
        
        # 确保 score 是一个纯 Python float
        page_scores.append(float(score))
        
    return torch.tensor(page_scores)

# --- 4. 运行实验 ---
print("正在构造数据...")
context, query, needle = create_haystack_data()

input_text = context + "\nQuestion: " + query
inputs = tokenizer(input_text, return_tensors="pt").to(device)

print("正在推理提取向量...")
with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)
    hidden_states = outputs.hidden_states[-2] 

q_len = len(tokenizer(query).input_ids)
# 处理可能的 BOS token 影响，只取最后一段
K_full = hidden_states[0, :-q_len, :] 
Q_query = hidden_states[0, -q_len:, :] 

# --- 寻找 Needle 位置 ---
needle_stripped = needle.strip()
start_char_idx = input_text.find(needle_stripped)

if start_char_idx == -1:
    print("Error: 找不到 Needle")
    exit()

prefix_text = input_text[:start_char_idx]
prefix_ids = tokenizer(prefix_text, add_special_tokens=True).input_ids
start_token_idx = len(prefix_ids)

target_page_idx = start_token_idx // 16
print(f"Needle Page Index: {target_page_idx}")

# --- 运行算法 ---
print("运行 Quest (Max)...")
scores_quest = calculate_page_scores(Q_query, K_full, method="Quest")

print("运行 Quest-K (Clustering)...")
scores_quest_k = calculate_page_scores(Q_query, K_full, method="Quest-K")

# --- 结果 ---
def get_rank(scores, target_idx):
    target_score = scores[target_idx]
    sorted_scores, indices = torch.sort(scores, descending=True)
    ranks = (indices == target_idx).nonzero(as_tuple=True)
    if len(ranks[0]) == 0: return -1, 0.0
    rank = ranks[0][0].item()
    return rank, target_score.item()

rank_q, score_q = get_rank(scores_quest, target_page_idx)
rank_qk, score_qk = get_rank(scores_quest_k, target_page_idx)

print("\n" + "="*50)
print(f"{'Method':<20} | {'Rank (Lower is better)':<25} | {'Score'}")
print("-" * 50)
print(f"{'Quest (Max)':<20} | {rank_q:<25} | {score_q:.4f}")
print(f"{'Quest-K (Yours)':<20} | {rank_qk:<25} | {score_qk:.4f}")
print("="*50)

# --- 绘图 ---
plt.figure(figsize=(12, 5))
show_range = 20
center = target_page_idx
start_p = max(0, center - show_range)
end_p = min(len(scores_quest), center + show_range)
x_axis = range(start_p, end_p)

plt.subplot(1, 2, 1)
plt.bar(x_axis, scores_quest[start_p:end_p], color='gray', alpha=0.5)
plt.bar(target_page_idx, scores_quest[target_page_idx], color='blue', label='Needle')
plt.title(f"Quest (Max)\nRank: #{rank_q+1}")
plt.legend()

plt.subplot(1, 2, 2)
plt.bar(x_axis, scores_quest_k[start_p:end_p], color='gray', alpha=0.5)
plt.bar(target_page_idx, scores_quest_k[target_page_idx], color='red', label='Needle')
plt.title(f"Quest-K (Clustering)\nRank: #{rank_qk+1}")
plt.legend()

plt.tight_layout()
plt.savefig("needle_test_final.png")
print("Done! 图表保存为 needle_test_final.png")