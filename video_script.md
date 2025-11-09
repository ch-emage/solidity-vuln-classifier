## SolidiScan AI Demo Script

**Scene 1 – Introduction (0:00–0:20)**
> Hi everyone, welcome to this quick walkthrough of SolidiScan AI.  
> If you've ever tried running Slither on a 0.4-era contract only to discover you're on the wrong compiler version, you know how painful pre-audit triage can be.  
> SolidiScan AI delivers instant vulnerability predictions for Solidity contracts and even explains them in plain English.

**Scene 2 – Problem Framing (0:20–0:50)**
> Traditional static analyzers like Slither are precise, but they require the right solc version, lots of setup, and careful interpretation of findings.  
> Developers often just want a first opinion: “Is this contract likely reentrancy-prone? Does it have access-control issues?”  
> SolidiScan’s classifier is trained on SmartBugs Curated data, so it already knows the hallmarks of reentrancy, unchecked external calls, DoS patterns, and more.

**Scene 3 – Quick Architecture (0:50–1:20)**
> Under the hood, a DistilBERT model runs on `dataset/train.csv` and `dataset/val.csv`, both derived from SmartBugs.  
> Once trained, the weights are stored in `model_out/final/`.  
> The Streamlit UI loads the tokenizer/model, tokenizes any uploaded `.sol` file, and shows the top three predicted classes with their probability.  
> If you want extra context, click “Explain this issue with AI,” and the OpenAI API produces a concise audit-style summary.

**Scene 4 – Live Demo (1:20–2:20)**
> Launch the app with `streamlit run app.py`.  
> Upload a sample contract—say `samples/reentrancy.sol`.  
> Watch the “Top Predictions” list: reentrancy at ~80% confidence, followed by lower probabilities for access-control and unchecked call.  
> The probability chart stays clamped between 0 and 1, so you can’t accidentally zoom.  
> Now hit “Explain this issue with AI.” The system generates a short rationale referencing the vulnerable function and suggests remediation steps.

**Scene 5 – Challenges & Results (2:20–2:50)**
> The main challenge was data scarcity—some SmartBugs categories only have 5–10 samples.  
> Even so, the classifier reaches around 0.80 accuracy and 0.82 macro F1 on the validation split.  
> The UI also had to be simplified: no more Slither toggles, no more solc path errors; just upload a contract and read the output.

**Scene 6 – Wrap-up (2:50–3:10)**
> SolidiScan AI is not a replacement for formal audits—but it gives developers a fast, intelligent “first opinion” before code ever hits production.  
> You can grab the repo, run the classifier, retrain it, and even plug in your own OpenAI key for explanations.  
> Thanks for watching—happy hacking, and stay secure!
