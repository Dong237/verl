cd /opt/tiger/open_verl

python3 -m pip install --user \
  'bytedray[default,serve,data,bytedance]' \
  'tensordict>=0.8.0,<=0.10.0,!=0.9.0' \
  accelerate bytecode codetiming datasets dill hydra-core \
  'numpy<2.0.0' pandas 'peft>=0.15.2' 'pyarrow>=15.0.0' \
  pybind11 pylatexenc wandb mathruler torchdata einops \
  qwen_vl_utils hf_transfer \
  'pydantic==2.11.9' 'pydantic-core==2.33.2' \
  'typing-extensions==4.15.0'
