%% PDAL
function [x,y,grad_norm,cputimes,iter_k,iiter_x,iiter_y,dis,dis1] = PDAL(x,y,tau0,A,opts,iter_max,x_star,y_star)

[Lf,~,gradf,~] = fFunction(opts.N,opts.M1,opts.Ainer1); % f(x) 的函数值，梯度，海瑟阵
[Lg,~,gradg,~] = gFunction(opts.M,opts.M2,opts.Ainer2); % g(y) 的函数值，梯度，海瑟阵
 % merit function
 grad = @(x,y) norm(gradf(x)+ A'*y,2)^2 + norm(gradg(y)-A*x,2)^2;
 %保存merit function values
 grad_norm = zeros(iter_max,1);
 cputimes = zeros(iter_max,1);
 dis = zeros(iter_max,1);
 dis1 = zeros(iter_max,1);
 iter_k = 1;
 iiter_x = 0;
 iiter_y = 0;
 grad_norm(1)=grad(x,y);
  dis1(1)=1;
 cputimes(1)=0;
 Win = opts.Win;
 theta = 1;
 tau = tau0;
 pi = 0.5;
 mu = 0.7;
 delt = 0.99;
 
 cputimes(1)=0;
 udiff = [x-x_star;y-y_star];
 dis(1)=udiff'*Win*udiff;
%% 迭代求解
while iter_k <= iter_max && cputimes(iter_k)<30 %&&  grad_norm(iter_k) > 1e-5 %dis1(iter_k) > 1e-9
    tic;
    x_old = x;
    z = x;
    
    
    inneriter_count_x =0;%内迭代计数器
    
    g1 = @(x) gradf(x) + A'*y+ (1/tau)*(x-x_old);
    g1norm=norm(g1(x),2)^2;
    beta = Lf+(1/tau);
    kappa = beta*tau;   
    t = (sqrt(kappa)-1)/(sqrt(kappa)+1);
    
    while g1norm > 1e-6 
        inneriter_count_x = inneriter_count_x+1;
        %x = x - (1/(Lf+1/tau))*g1(x);
        z_old = z;
        z = x - g1(x)/beta;
        x = (1+t)*z - t*z_old; 
        g1norm = norm(g1(x),2)^2;
    end
    xdif = x-x_old;
    tau_old = tau;
    tau = tau_old + (tau_old*(sqrt(1+theta)) - tau_old)*rand();
    while true
        z1 = y;
    y_old = y;
    theta = tau/tau_old;
    x_m = x+ theta*xdif;
    sigma = pi*tau;
    g2 = @(y) gradg(y) - A*x_m + (1/sigma)*(y-y_old);
    g2norm = norm(g2(y),2)^2;
    inneriter_count_y =0;%内迭代计数器
 
    beta1 = Lg+(1/sigma);
    kappa1 = beta1*sigma;
    t1 = (sqrt(kappa1)-1)/(sqrt(kappa1)+1);
    while g2norm > 1e-6
        inneriter_count_y =inneriter_count_y +1;
        %y = y - (1/(Lg+1/sigmma))*g2(y);
        z1_old = z1;
        z1 = y - g2(y)/beta1;
        y = (1+t1)*z1 - t1*z1_old;
        g2norm = norm(g2(y),2)^2;
    end
    ydif = y-y_old;
    cdt1 = sqrt(pi)*tau*norm((A'*ydif),2);
    cdt2 = delt*norm(ydif,2);
    if cdt1 <= cdt2
     break;
    else
        tau = mu*tau;
    end

    end
    
    iter_k = iter_k + 1;
    iiter_x = iiter_x + inneriter_count_x;
    iiter_y = iiter_y + inneriter_count_y;
    
   
    elapsedTime = toc;
    cputimes(iter_k) = cputimes(iter_k - 1) + elapsedTime;
    grad_norm(iter_k) = grad(x,y);
    udiff1 = [x-x_old;y-y_old];
    udiff = [x-x_star;y-y_star];
    dis(iter_k) = udiff'*Win*udiff;
    dis1(iter_k) = udiff1'*udiff1;
    
end
cputimes = cputimes(1:iter_k);

dis = dis(1:iter_k);


end
