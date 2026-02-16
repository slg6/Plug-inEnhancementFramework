**Parameters that need to be set**

{

  "vocab_path": "models/encryptd_vocab.txt",

  "train_path":f"{tsv_path}train_enhanced{str(sample)}_{str(enhance_factor)}_dataset.tsv",

  "dev_path": f"{tsv_path}valid_{str(sample)}_dataset.tsv",

  "test_path": f"{tsv_path}test_{str(sample)}_dataset.tsv",

  "pretrained_model_path": "models/pre-trained_model.bin/nomoe_bertflow_pre-trained_model.bin-120000",

  "epochs_num": 4,

  "earlystop": 4,

  "batch_size": 16,

  "embedding": "word_pos_seg",

  "encoder": "transformer",

  "mask": "fully_visible",

  "seq_length": 320,

  "learning_rate": 6e-5,

  "report_steps": 1,

  "samples": sample,

  "add_feature": True,

}