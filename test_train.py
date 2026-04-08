import os
from train import train_and_evaluate

def test_returns_dict():
    results = train_and_evaluate()
    assert isinstance(results, dict), "Return value should be a dictionary."

def test_accuracy_range():
    results = train_and_evaluate()
    test_acc = results['test_evaluation']['accuracy']
    assert 0.0 <= test_acc <= 1.0, f"Accuracy should be between 0 and 1, but got {test_acc}."

def test_contains_keys():
    results = train_and_evaluate()
    assert 'cross_validation' in results, "'cross_validation' key is missing."
    assert 'test_evaluation' in results, "'test_evaluation' key is missing."
    assert 'dataset' in results, "'dataset' key is missing."

def test_creates_results_json():
    # Make sure we clean up before test so we know it was created
    if os.path.exists("results.json"):
        os.remove("results.json")
        
    train_and_evaluate()
    assert os.path.exists("results.json"), "results.json file was not created."
