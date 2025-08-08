FROM sh-harbor.mthreads.com/mt-ai/musa-pytorch-release-py310:rc4.2.0-v2.1.0-ph1

# Update package lists and install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    git \
    clang-format \
    clangd-15 \
    vim \
    zsh \
    mc \
    && rm -rf /var/lib/apt/lists/*

# Install oh-my-zsh
RUN sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended

# Install zsh-autosuggestions
RUN git clone https://github.com/zsh-users/zsh-autosuggestions ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-autosuggestions

# Configure zsh
RUN sed -i 's/ZSH_THEME="robbyrussell"/ZSH_THEME="ys"/' ~/.zshrc && \
    sed -i 's/plugins=(git)/plugins=(git zsh-autosuggestions)/' ~/.zshrc

# Create a non-root user
ARG USERNAME=devuser
ARG USER_UID=1000
ARG USER_GID=$USER_UID


# Create the user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    # [Optional] Add sudo support
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME \
    && usermod -aG render $USERNAME \
    && usermod -aG video $USERNAME \
    && rm -rf /var/lib/apt/lists/*

# Remove default 'ubuntu' user (UID 1000) to prevent devcontainer permission conflicts
# Ref: https://github.com/rapidsai/devcontainers/pull/373
RUN if grep ubuntu:x:1000:1000 /etc/passwd >/dev/null; then userdel -f -r ubuntu; fi

# Copy zsh configuration to the new user's home
RUN cp -r /root/.oh-my-zsh /home/$USERNAME/.oh-my-zsh && \
    cp /root/.zshrc /home/$USERNAME/.zshrc && \
    chown -R $USERNAME:$USERNAME /home/$USERNAME/.oh-my-zsh && \
    chown $USERNAME:$USERNAME /home/$USERNAME/.zshrc

COPY install/start.sh /install/start.sh
COPY install/install_vim_plug.sh /install/install_vim_plug.sh
COPY install/.vimrc /install/.vimrc
RUN chmod 777 /install/start.sh
RUN chmod 777 /install/.vimrc


# Switch to non-root user
USER $USERNAME
WORKDIR /home/$USERNAME

# Install python
COPY install/install_python.sh /install/install_python.sh
RUN bash /install/install_python.sh py310

# conda
ENV PATH="/home/devuser/conda/bin:$PATH"
ENV PATH="/home/devuser/conda/envs/py310/bin:$PATH"

# Install python packages
COPY install/install_python_packages.sh /install/install_python_packages.sh
COPY install/torch-2.5.0-cp310-cp310-linux_x86_64.whl /install/torch-2.5.0-cp310-cp310-linux_x86_64.whl
COPY install/torch_musa-2.1.0-cp310-cp310-linux_x86_64.whl /install/torch_musa-2.1.0-cp310-cp310-linux_x86_64.whl
RUN bash /install/install_python_packages.sh
RUN echo "source activate py310" >> /home/devuser/.zshrc


# Set zsh as default shell
ENV SHELL=/bin/zsh
ENV TERM=xterm-256color

ENTRYPOINT ["/install/start.sh"]
