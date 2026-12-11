## VIC-Z algorithm
* explainable and generalisable image classification
* it is strongly suggested to read our preprint before moving on

#### installation
* pip install -r requirements.txt
* download and copy MNIST dataset into directory /large_files/, tested format is mnist.npz

#### running experiments
* python image_recognition/vic_main.py (main programme)
* python model_analysis/evaluation.py (to summarise experimental results)

#### tested platforms
* MacOS
* Windows
* python 3.10

#### Limitations
* This algorithm needs further polishing on implementation details, refinement of parameters, improvement on classification accuracy, literature review, comparison tests and collecting experimental results, but is suspended.
* current implementation highly likely to contain bugs, further development is halted due to funding restrictions.

#### about LLM
* development heavily depends on assistive LLM agent, however, this does not mean that assistive LLM is indispensable, on the contrary, human prompts direct algorithm design while AI only plays an assistive role to speed up progress, this complies with our perspective that present stage AI such as agents backed by LLMs are far from high intelligence

## BenAI Lab
* [Homepage on GitHub](https://ben-ai-lab.github.io)
* [official website](http://benai.com.cn/en/benai-lab)
