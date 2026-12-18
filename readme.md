## VIC-Z algorithm
* explainable and generalisable image classification
* human-like image recognition
* our preprint ***VIC-Z: Explainable and Generalisable Zero-Shot Image Classification*** 
* before moving on, it is highly suggested to read our preprint on preprints.org [here](https://www.preprints.org/manuscript/202612.1662) or an updated preprint on Github [here](vic_z_preprint.pdf) or the latest version from our website [here](http://benai.com.cn/wp-content/uploads/vic_z_preprint.pdf), the preprint is not final but worth reading

#### main features
* model size: pico (tens of parameters)
* neither training nor pretrained models are required
* best visual explainability (understandable to humans)
* best text explainability (understandable to humans)
* theoretically, accuracy can be arbitrarily high by fine-tuning parameters
* take a look at [initial experiment results](experiment_results/VIC_similarity_report_EN.md) 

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

#### LLM usage 
* development heavily depends on assistive LLM agent, however, this does not mean that assistive LLM is indispensable, on the contrary, human prompts direct algorithm design while AI only plays an assistive role to speed up progress, this complies with our perspective that present stage AI such as agents backed by LLMs are far from high intelligence

#### to cite our work
```@misc{huang2026vicz,
  title={{VIC-Z: Explainable and Generalisable Zero-Shot Image Classification}},
  author={Chenxi Huang},
  howpublished={Preprints.org},
  year={2026},
  month={dec},
  day={16},
  version={v1},
  note={Preprint, not peer-reviewed},
  doi={10.20944/preprints202612.1662.v1},
  url={https://www.preprints.org/manuscript/202612.1662}
}
```

## BenAI Lab
* [Homepage on GitHub](https://ben-ai-lab.github.io)
* [official website](http://benai.com.cn/en/benai-lab)
