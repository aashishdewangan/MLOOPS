from sklearn.kernel_ridge import KernelRidge
from misc import load_data, get_X_y, evaluate_model_on_test

def model_factory():
    return KernelRidge(alpha=1.0, kernel='rbf')

def main():
    df = load_data()
    X, y = get_X_y(df)
    avg_mse, mses = evaluate_model_on_test(model_factory, X, y,
                                           n_repeats=5, test_size=0.2,
                                           base_random_state=100, verbose=True)
    print("\n=== KernelRidge Results ===")
    print(f"Average test MSE over 5 runs: {avg_mse:.4f}")
    print("Individual MSEs:", [round(m,4) for m in mses])

if __name__ == "__main__":
    main()
