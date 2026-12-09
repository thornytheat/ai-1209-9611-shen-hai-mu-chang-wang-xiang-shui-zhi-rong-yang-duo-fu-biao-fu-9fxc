PYTHONPATH := src
PYTHON := python3

.PHONY: test demo bench catchup replay serve

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mariculture_do_mask.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mariculture_do_mask.cli bench --items 2000

catchup:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mariculture_do_mask.cli catch-up --items 1000

replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mariculture_do_mask.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mariculture_do_mask.cli serve --host 0.0.0.0 --port 8000
