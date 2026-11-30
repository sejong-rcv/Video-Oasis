# setting configuration
model_path=../data/models/Qwen3-Omni-30B-A3B-Instruct
output_path=./experiments/Qwen3-Omni-30B-A3B-Instruct/
master_port=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')

# experiment configuration
task=v_oasis
max_frames=128
video_min_pixels=$((16 * 32 * 32))
video_max_pixels=$((256 * 32 * 32))
video_total_pixels=$((128000 * 32 * 32))

accelerate launch --num_processes=8 --main_process_port=$master_port -m lmms_eval.__main__ \
    --model qwen3_omni \
    --model_args pretrained=$model_path,max_frames=$max_frames,fps=1,video_min_pixels=$video_min_pixels,video_max_pixels=$video_max_pixels,video_total_pixels=$video_total_pixels \
    --tasks "$task" \
    --batch_size 1 \
    --log_samples \
    --output_path "${output_path}"
