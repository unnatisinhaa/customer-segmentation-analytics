# Dataset

This project uses the **UCI Bank Marketing Dataset** (45,211 customers).

The raw data is **not committed** to keep the repository lightweight. Download it as follows:

## Download

1. Go to <https://archive.ics.uci.edu/dataset/222/bank+marketing>
2. Download the ZIP and extract it.
3. Place the file `bank-full.csv` in this `data/` folder:

```
data/bank-full.csv
```

Alternatively, from the command line:

```bash
curl -L -o bank.zip "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
unzip bank.zip           # contains a nested bank.zip
unzip bank.zip -d bank   # extract bank-full.csv from the inner archive
mv bank/bank-full.csv data/bank-full.csv
```

The file is semicolon-separated (`;`) with a header row.

## Citation

Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank
telemarketing.* Decision Support Systems, 62, 22–31.
