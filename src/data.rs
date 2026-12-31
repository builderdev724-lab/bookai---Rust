pub struct Book {
    pub category: String,
    pub name: String,
    pub text: String,
}

pub fn load_books(root: &str) -> std::io::Result<Vec<Book>> {
    let mut books = Vec::new();
    for folder in std::fs::read_dir(root)? {
        let folder = folder?.path();
        if!(folder.is_dir()) {continue;}
        let category = folder.file_name().unwrap().to_string_lossy().into_owned();
        for file in std::fs::read_dir(&folder)? {
            let path = file?.path();
            if path.extension().map_or(true, |x| x != "txt") {continue;}
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(&path)?;
            books.push(Book {category: category.clone(), name, text});
        }
    }


    Ok(books)
}