syntax on

au BufReadPost * if line("'\"") > 1 && line("'\"") <= line("$") | exe "normal! g'\"" | endif

au BufRead,BufNewFile *.mu set filetype=cuda
au BufRead,BufNewFile *.muh set filetype=cuda

set nocompatible
set noshowmode
set showcmd
set smartindent
set expandtab
set softtabstop=2
set shiftwidth=2
set tabstop=2
set number
set relativenumber
set showmatch
set laststatus=2
set hlsearch
set backspace=indent,eol,start
set mps+=<:>

call plug#begin('~/.vim/plugged')
Plug 'itchyny/lightline.vim'
Plug 'tomasr/molokai'
call plug#end()

colorscheme molokai
