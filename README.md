# Elena Kalinina — Technical Blog & Notes

Personal engineering and research blog hosted on GitHub Pages: [https://elena-kalinina.github.io](https://elena-kalinina.github.io)

Built with native Jekyll using the Minima theme (zero local build dependencies required by GitHub Pages).

## Adding a New Post

1. Create a new markdown file in `_posts/` with the naming convention:
   ```
   _posts/YYYY-MM-DD-title-of-post.md
   ```
2. Add the YAML front matter at the top:
   ```yaml
   ---
   layout: post
   title: "Your Post Title"
   date: YYYY-MM-DD HH:MM:SS +0100
   categories: [category1, category2]
   tags: [tag1, tag2]
   excerpt: "A short 1-2 sentence summary."
   ---
   ```
3. Commit and push to `main`:
   ```bash
   git add .
   git commit -m "Add new post: Your Title"
   git push origin main
   ```
   GitHub Pages builds and updates the live site in ~30 seconds.

## Linking Project Repositories

When publishing a replication or project writeup, add a callout banner at the top of the post linking to your code repository:
```markdown
> 📦 **Code & Reproduction Repository:** [github.com/elena-kalinina/your-repo](https://github.com/elena-kalinina/your-repo)
```

## Testing Locally (Optional)

If you want to preview changes locally before pushing:
```bash
bundle install
bundle exec jekyll serve
# Open http://localhost:4000 in your browser
```
*(Local preview is optional; pushing directly to GitHub automatically builds and deploys your site).*

## Switching Frameworks in the Future

Because all posts are standard Markdown files with standard YAML front matter, you can migrate this repository to **Astro**, **Hugo**, **Quartz**, or **VitePress** at any time without re-authoring any articles.
