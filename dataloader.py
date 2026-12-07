import pandas as pd
import yfinance as yf

spx = yf.download("^GSPC", start="2016-01-01", end="2026-01-01",
                  auto_adjust=True, progress=False)["Close"]["^GSPC"]
spx.name = "SPX"
spx = spx.to_frame()
spx.to_csv("snp500.csv")
