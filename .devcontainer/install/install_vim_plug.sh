#!/bin/bash

cp /install/.vimrc /home/devuser/.vimrc

curl -fLo ~/.vim/autoload/plug.vim --create-dirs \
        https://raw.githubusercontent.com/junegunn/vim-plug/master/plug.vim

vim -E -u ~/.vimrc -c "PlugInstall" -c "qa"
