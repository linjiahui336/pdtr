function [Lf,f,gradf,hessf] = fFunction(N,M1,A)

% %逻辑回归加二次函数
    % 定义参数
     
     % M1 = 200; % 样本数量
     % A = randn(M1,N); % 随机生成的矩阵 A
     %lambda =1e-2;
    lambda = 0.5; % 正则化参数
    Lf = 2*lambda + 0.25*norm(A)^2/M1;
    H_reg = 2 * lambda * eye(N);
    f = @(x) objfunction(x, A, M1, lambda);
    gradf = @(x) gradfunction(x, A, M1, lambda);
    hessf = @(x) hessfunction(x, A, M1, H_reg);
end

function obj = objfunction(x, A, M1, lambda)
     Ax = A * x;
     obj = sum(log(1 + exp(-abs(Ax))) + max(0, -Ax)) / M1 + lambda * (x' * x);
end

function grad = gradfunction(x, A, M1, lambda)
    Ax = A * x;
    prob = 1 ./ (1 + exp(Ax)); 
    grad = (-A' * prob) / M1 + 2 * lambda * x;
end

% function hess = hessfunction(x, A, M1, H_reg)
%     Ax = A * x;
%     prob = 1 ./ (1 + exp(Ax)); 
%     W_diag = prob .* (1 - prob); % 这是一个 M1 x 1 的向量 
%     hess = (A' * (W_diag .* A)) / M1 + H_reg;
% end
function hess = hessfunction(x, A, M1, H_reg)
    %随机抽取 10% 的样本索引
    batch_size = floor(0.1 * M1);
    idx = randperm(M1, batch_size);
    A_sub = A(idx, :);
    Ax_sub = A_sub * x;
    prob = 1 ./ (1 + exp(Ax_sub));
    W_diag = prob .* (1 - prob);
    hess = (A_sub' * (W_diag .* A_sub)) / batch_size + H_reg;

    % Ax = A * x;
    % prob = 1 ./ (1 + exp(Ax));
    % W_diag = prob .* (1 - prob); 
    % hess = (A' * (W_diag .* A)) / M1 + H_reg;
end