Last modified 2026-12-02. Update the model guidance and this date when new models become available or model capabilities change.

# Neutron Imaging GUI

- Delegate at your discretion when an independent task or verification would improve the work. Define a bounded deliverable and stopping point, and combine and verify the results.
- Use GPT-6.2 Sol for routine coding, testing, and audits. Increase reasoning effort on Sol first. Reserve GPT-6.2 Astra for narrowly scoped engineering or scientific questions that need it.
- The Qt GUI lives in `src/neutron_imaging_gui`. The adjacent `../NeutronImagingTools` checkout supplies scientific processing and checkpoint storage. Trace changes through the GUI entry point and backend before changing a shared contract.
- Preserve raw TIFFs and immutable checkpoints. Use temporary datasets to test processing and workspace save/reopen. Verify that reopened projects select the saved data and viewer.
- Run focused tests in the `tomopy` environment. For the GUI suite, run `QT_QPA_PLATFORM=offscreen python -m pytest --disable-plugin-autoload -q tests` with both checkouts available on the Python path. Check worker or GPU behavior on the matching hardware when the change depends on it.

[Codex project instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md) · [Subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents) · [Model selection](https://developers.openai.com/api/docs/guides/model-selection)
