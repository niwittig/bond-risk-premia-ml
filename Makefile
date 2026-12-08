.PHONY: all fast data test forecast report
all: ; bash run_all.sh
fast: ; bash run_all.sh --fast
data: ; python -m src.data.download && python -m src.data.build
test: ; python -m pytest -q
forecast: ; python -m src.pipeline
report: ; python -m src.report
