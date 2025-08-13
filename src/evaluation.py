from sklearn.metrics import mean_absolute_error

def evaluate_forecast(actual, predicted):
    return mean_absolute_error(actual, predicted)
