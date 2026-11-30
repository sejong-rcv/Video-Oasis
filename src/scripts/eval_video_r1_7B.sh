# setting configuration
model_path=${MODEL_PATH:-../data/models/Video-R1-7B}
output_path=./experiments/Video-R1-7B-transformers/
master_port=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')

# experiment configuration
task=v_oasis
max_frames=128

accelerate launch --num_processes=8 --main_process_port=$master_port -m lmms_eval.__main__ \
    --model video_r1 \
    --model_args pretrained=$model_path,max_frames=$max_frames,fps=1 \
    --gen_kwargs max_new_tokens=1024,do_sample=True,temperature=0.1,top_p=0.001,top_k=0 \
    --tasks "$task" \
    --batch_size 1 \
    --log_samples \
    --output_path "${output_path}"
