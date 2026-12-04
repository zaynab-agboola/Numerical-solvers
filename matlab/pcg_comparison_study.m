function results = pcg_comparison_study()
% PCG_COMPARISON_STUDY  Preconditioned conjugate gradient on the 1D Poisson problem.
%
%   -u'' = f on (0,1), u(0) = u(1) = 0, f(x) = -6*pi*cos(3*pi*x) + 9*pi^2*x.*sin(3*pi*x)
%   discretised with central finite differences. Iteration counts are compared for
%   (a) no preconditioner, (b) Jacobi, (c) SSOR (symmetric Gauss-Seidel, omega = 1)
%   and (d) incomplete Cholesky with zero fill-in, IC(0).
%
%   The matrix is stored in sparse format, so meshes down to h = 1/1024 stay fast.

    h_values = 1 ./ [8 16 32 64 128 256 512 1024];
    tol = 1e-10;
    max_iter = 100000;

    iters = zeros(numel(h_values), 4);

    fprintf('    h     | No precond | Jacobi | SSOR | IC(0)\n');
    fprintf('-----------------------------------------------\n');

    for k = 1:numel(h_values)
        h = h_values(k);
        N = round(1/h);

        % Interior grid points and right-hand side
        x = (h:h:1-h)';
        f = -6*pi*cos(3*pi*x) + 9*pi^2*x.*sin(3*pi*x);

        % Sparse finite-difference matrix (tridiagonal: -1, 2, -1) / h^2
        e = ones(N-1, 1);
        A = spdiags([-e 2*e -e], -1:1, N-1, N-1) / h^2;

        % Splitting A = D + L + U
        D = spdiags(diag(A), 0, N-1, N-1);
        L = tril(A, -1);
        U = triu(A, 1);

        % (a) no preconditioner
        [~, ~, ~, iters(k,1)] = pcg(A, f, tol, max_iter);

        % (b) Jacobi preconditioner M = D
        [~, ~, ~, iters(k,2)] = pcg(A, f, tol, max_iter, D);

        % (c) SSOR / symmetric Gauss-Seidel: M = (D + L) D^{-1} (D + U),
        %     passed as two triangular factors M1 = (D + L) D^{-1}, M2 = D + U
        [~, ~, ~, iters(k,3)] = pcg(A, f, tol, max_iter, (D + L) / D, D + U);

        % (d) incomplete Cholesky with zero fill-in: M = Lc * Lc'
        Lc = ichol(A);                     % lower-triangular factor
        [~, ~, ~, iters(k,4)] = pcg(A, f, tol, max_iter, Lc, Lc');

        fprintf('1/%-6d |  %8d  | %6d | %4d | %5d\n', N, iters(k,:));
    end

    results = array2table([1 ./ h_values' iters], ...
        'VariableNames', {'N', 'none', 'jacobi', 'ssor', 'ichol'});

    figure;
    loglog(1 ./ h_values, iters, 'o-', 'LineWidth', 1.5);
    xlabel('Number of intervals N = 1/h'); ylabel('CG iterations');
    legend('No preconditioner', 'Jacobi', 'SSOR', 'IC(0)', 'Location', 'northwest');
    grid on; title('PCG iterations for the 1D Poisson problem');
end
